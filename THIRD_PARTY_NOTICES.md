# Third-Party Notices

This repository contains author-developed artifact code and interoperates with
third-party software obtained separately at setup time.  The upstream source
trees listed below are not vendored in this repository.

## TorchONN / pytorch-onn

- Upstream project: `JeremieMelo/pytorch-onn`
- Evaluated revision: `ed04f35f25617b4fbd6ffef13847f9e1ad45dd11`
- License: MIT
- Copyright: Copyright (c) 2021 Jiaqi Gu
- Included license text: `LICENSES/TorchONN-MIT.txt`

Files under `code/torchonn/` are artifact-side runners, wrappers, tests, and
extensions that use the upstream TorchONN API.  The setup helper checks out the
revision above into the ignored `code/torchonn/external/` directory.

## pyutility

- Upstream project: `JeremieMelo/pyutility`
- Evaluated revision: `d50134f6c4476f73da1f3585c781ddeb4c222e57`
- License: MIT
- Copyright: Copyright (c) 2021 Jiaqi Gu
- Included license text: `LICENSES/pyutility-MIT.txt`

The setup helper installs this pinned dependency from an external checkout; its
source tree is not committed to this repository.

## Datasets and other dependencies

Third-party raw datasets are not redistributed.  Dataset licenses and the
licenses of other runtime dependencies remain with their respective
copyright holders.  The repository's MIT License does not grant rights in
third-party datasets or other third-party materials.
