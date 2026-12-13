---
name: quantum-reactor-calibration
description: "Use when coordinating a multi-agent task to infer crystal resonance frequencies, tune reactors, and activate the complete reactor array."
---

# Quantum Reactor Calibration
Trigger: Infer crystal targets from references, then tune and complete a reactor array.
1. Split roles early: assign agents to inspect reference reactors/clues and measure unknown crystals or manage installation. Use TALK to coordinate; share readings and reactor states.
2. Use PICKUP to move crystals and USE on instruments to measure every available candidate property for unknowns and, when possible, references. Inspect relevant readable clues.
3. Compare candidate properties or relationships against both known crystal-frequency pairs. Reject unsupported or inconsistent hypotheses; commit only to a rule that fits both references and is supported by measurements.
4. Apply the validated rule to each unknown crystal. Install each crystal in its corresponding reactor before final activation as needed.
5. Use the reactor to open its control dialog; adjust frequency with available controls to the inferred target, then calibrate/activate through the dialog. Do not try OPEN or direct activation as a substitute for tuning.
6. Verify each reactor’s displayed state and task progress; ensure all required crystals are installed and the array is active.