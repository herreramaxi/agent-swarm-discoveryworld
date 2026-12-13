---
name: quantum-reactor-calibration
description: "Use when coordinating a multi-agent lab task to infer crystal-specific reactor settings, install crystals, and activate the system."
---

# Quantum Reactor Calibration
Trigger: A lab task requires inferring crystal-specific reactor settings, installing crystals, and activating the system.
1. Split roles early: one agent surveys instruments and measures reference/target crystals; another checks reactor controls and handles tuning and installation. Share readings and hand off before changing controls.
2. Inspect action options and confirm access. Use `PICKUP` for portable crystals/tools, `USE` an instrument on a crystal to measure it, and `TALK` to a reactor to inspect or adjust controls.
3. Put crystals on a surface before measuring if carried objects cannot be targeted; ensure the instrument and crystal are accessible, then collect consistent measurements across references and targets.
4. Test all available properties and instruments against crystals with known settings. Infer a rule only when the same candidate relationship consistently explains the references; apply it to each target.
5. Tune each corresponding reactor through its controls, verify the displayed setting, then install the matching crystal. Confirm observable reactor activation and task progress.