# bse-recon

Utilities for working with triangulated BSE detector geometry and visualization tools used in BSE-based surface reconstruction workflows.

## Install (development)
```bash
git clone <your-repo-url>
cd bse_recon
pip install -e .
```
## Optional plotting style

If you want the SciencePlots style:
```bash
pip install -e ".[science]"
```
## Usage - Quickstart

```python
from bse_recon import detector_from_inp, plot_detector_2d, plot_detector_3d

plate = detector_from_inp("path/to/detector.inp")

plot_detector_2d(plate)
plot_detector_3d(plate)
```
## Example to create a detector from an INP file and plot it
```python
from bse_recon import detector_from_inp, plot_detector_2d, plot_detector_3d, apply_science_style

def main():
    apply_science_style()  # safe even if scienceplots isn't installed
    plate = detector_from_inp("detector.inp")  # change to your file
    plot_detector_2d(plate)
    plot_detector_3d(plate)

if __name__ == "__main__":
    main()
```
## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing
Contributions are welcome! Please open an issue or submit a pull request for any improvements or bug fixes.

## Acknowledgments
This package was inspired by the need for efficient tools to handle BSE detector geometries in surface reconstruction workflows. It is based on the work of various contributors in the field of electron microscopy and computational geometry, notably Jakob Renner and colleagues. You can find the article here: [DOI:10.3390/jmmp7030087](https://doi.org/10.3390/jmmp7030087). 
Special thanks to the open-source community for providing libraries and tools that made this project possible.

## References
- Renner, J.; Grund, J.; Markl, M.; Körner, C. A Ray Tracing Model for Electron Optical Imaging in Electron Beam Powder Bed Fusion. J. Manuf. Mater. Process. 2023, 7, 87. https://doi.org/10.3390/jmmp7030087 
- SciencePlots: https://github.com/garrettj403/SciencePlots