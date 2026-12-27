# Maresono audio and model files

The Bassimat Software License covers the original program. Use the supplied sound worlds with Maresono and release your own original music under its output terms. Published CC0 recordings keep their dedication.

The reference recordings, model parameters and browser filter coefficients are different materials. Do not infer a grant to redistribute them separately from the license on the program or the dedication on a finished recording. For separate permission, [contact Matteo Bassi](https://bassimatte.github.io/#contact).

## Recording and model credits

Matteo Bassi recorded the original ocean drum performances for Calma, Onda Lunga, Profondo and Tempesta. The models describe the tone and changing intensity of each recording. The player uses these measurements to shape new sounds. The original WAV files are not included.

[train.py](train.py) analyzes the recordings. [build_browser_models.py](build_browser_models.py) converts the resulting .npz models into browser filters and a manifest. The [checksums](MODEL-SHA256SUMS) identify the distributed data. From the repository root, run `shasum -a 256 -c MODEL-SHA256SUMS` to verify it. Refresh the checksums and credits if the source recordings or models change.
