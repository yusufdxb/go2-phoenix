# Contributing

```bash
pip install -e ".[play,dev,real]" && phoenix fetch --model-only
ruff check src tests && black --check src tests
pytest tests -m "not sim and not ros"
```

- **Say what was tested.** Simulation, software and robot are three different things. Results come with the
  script that recomputes them.
- **Released policies do not change.** A new one gets a new name, its hashes and its limits in
  `policies/registry.json`.
- **Files listed in `policies/hardware_code.json` stay byte-identical** to the code that ran on the robot. Put
  new behaviour next to them.
- **Changes to what the motors get** need the owner of the robot and an item of the
  [January checks](docs/command_ownership.md#checks-on-the-robot-in-january-in-order-of-risk).
- A change that moves the benchmark explains why and updates `benchmarks/v1.json` in the same commit.
