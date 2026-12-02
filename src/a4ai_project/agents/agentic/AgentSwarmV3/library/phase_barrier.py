from collections.abc import Callable
import threading
from typing import Any


class PhaseBarrier:
    """Dynamic multi-party barrier (Phaser) with zero timeouts.

    Tracks the set of currently active (`registered`) participants. Each phase
    completes deterministically as soon as every registered participant has
    arrived (`_arrived >= _registered`), invoking `on_advance(phase)` exactly
    once before releasing all waiting callers together.

    Participants that temporarily park on external events (such as waiting for
    a Blackboard message) call `deregister()`, shrinking the active set and
    immediately advancing the current phase if all remaining active peers had
    already arrived.
    """

    def __init__(
        self,
        participants: list[str] | set[str] | None = None,
        *,
        on_advance: Callable[[int], Any] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._registered: set[str] = set(participants or ())
        self._arrived: set[str] = set()
        self._phase: int = 0
        self._phase_results: dict[int, Any] = {}
        self._stopped: bool = False
        self.on_advance = on_advance

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def phase(self) -> int:
        with self._lock:
            return self._phase

    def is_stopped(self) -> bool:
        with self._lock:
            return self._stopped

    def active_participants(self) -> set[str]:
        with self._lock:
            return set(self._registered)

    def register(self, participant: str) -> None:
        """Register or re-register a participant in the active barrier set."""
        with self._cond:
            if not self._stopped:
                self._registered.add(participant)

    def deregister(
        self, participant: str, *, allow_empty: bool = False
    ) -> tuple[bool, str]:
        """Remove `participant` from the active barrier set.

        When `allow_empty=False` (used before blocking on a message inbox),
        refuses to deregister the last active participant so total swarm
        deadlock (`_registered == empty`) is structurally impossible.

        When `allow_empty=True` (used on permanent thread exit), always
        removes `participant` and wakes any remaining waiters if empty.
        """
        with self._cond:
            if self._stopped:
                self._registered.discard(participant)
                self._arrived.discard(participant)
                self._cond.notify_all()
                return True, "stopped"

            if not allow_empty:
                remaining = self._registered - {participant}
                if not remaining:
                    return (
                        False,
                        "Cannot wait for a message: no active teammates remain to "
                        "wake you (all teammates are already waiting or you are solo). "
                        "Stay active and act or message a teammate.",
                    )

            self._registered.discard(participant)
            self._arrived.discard(participant)

            if self._registered and self._arrived >= self._registered:
                self._advance_phase_locked()
            elif not self._registered:
                self._cond.notify_all()

            return True, "deregistered"

    def arrive_and_await(self, participant: str) -> tuple[int, Any, bool]:
        """Submit `participant`'s turn for the current phase and wait for advance.

        Returns `(completed_phase, advance_result, stopped)`.
        """
        with self._cond:
            if self._stopped:
                return self._phase, None, True

            self._registered.add(participant)
            my_phase = self._phase
            self._arrived.add(participant)

            if self._arrived >= self._registered:
                result = self._advance_phase_locked()
                return my_phase, result, False

            while self._phase == my_phase and not self._stopped:
                self._cond.wait()

            if self._phase > my_phase:
                return my_phase, self._phase_results.get(my_phase), False

            return self._phase, None, True

    def stop(self) -> None:
        """Permanently stop the barrier and immediately unblock all waiters."""
        with self._cond:
            self._stopped = True
            self._arrived.clear()
            self._cond.notify_all()

    def _advance_phase_locked(self) -> Any:
        completed_phase = self._phase
        self._phase += 1
        self._arrived.clear()

        result = self.on_advance(completed_phase) if self.on_advance is not None else None
        self._phase_results[completed_phase] = result
        stale_phase = completed_phase - 16
        if stale_phase in self._phase_results:
            self._phase_results.pop(stale_phase, None)

        self._cond.notify_all()
        return result
