# Image Sharpening as a Graph Laplacian Operator with Eigenvalue Analysis and Orthogonal Diagonalization of Edge-Weighted Kernels

**Kevin Sie – 13525053**  
IF2123 Aljabar Linier dan Geometri, Institut Teknologi Bandung  
Semester I, 2026/2027

This repository contains the Python implementation and experimental results for my IF2123 paper. It extends my [Discrete Mathematics project](https://github.com/kevinsie23/Graph-Based-Representation-of-Digital-Images-for-Adaptive-Edge-Sharpening) by expressing image sharpening as a matrix operation on a graph of neighboring pixels.

## How to run

Download or clone the repository. Open a terminal in the folder containing `main.py` and run the following commands.

```bash
python -m pip install -r requirements.txt
python main.py
python verify.py
```

The five input images are included in [images](images/). The program runs offline after installation. I used Python 3.12, NumPy 2.3.5 and Pillow 13.0.0 for the reported results.

## Image sharpening

Each pixel is connected to its horizontal and vertical neighbors. For a fixed set of weights, the sharpened image is given by

$$
y = (I + L)x = U(I + \Lambda)U^T x.
$$

The program evaluates four ways of assigning a weight to each pair of neighboring pixels. Here, $d$ is their absolute intensity difference.

| Method | Edge weight |
| --- | --- |
| Standard | $1$ |
| Threshold | $0$ for $d \leq 20$, otherwise $\lfloor 45d/255 \rfloor / d$ |
| Difference | $d^2/(d^2+400)$ |
| Similarity | $400/(d^2+400)$ |

The program processes each pair directly for full images. It constructs and diagonalizes the Laplacian matrix for an isolated 8 × 8 patch of Kodak image 02. The threshold leaves 19 edges and 45 connected components. The matrix has 45 zero eigenvalues within a tolerance of 10⁻⁹.

<img src="paper/spectrum.png" width="540" alt="Sorted Laplacian eigenvalues for each of the four methods">

## Sample output

The following crops show the same part of Kodak image 02. Gaussian noise with a standard deviation of 5 was added after blurring.

| Original | Noisy input | Standard |
| :---: | :---: | :---: |
| ![Original](paper/2Original.png) | ![Input](paper/2Input.png) | ![Standard](paper/2Standard.png) |
| **Threshold** | **Difference** | **Similarity** |
| ![Threshold](paper/2Threshold.png) | ![Difference](paper/2Difference.png) | ![Similarity](paper/2Similarity.png) |

## Results

Each original grayscale image was blurred with a 5 × 5 Gaussian kernel with a standard deviation of 1.5. The first condition used five blurred images. The second used five noise realizations per image, giving 25 noisy inputs. PSNR and SSIM were measured against the original grayscale images before rounding the outputs for display.

| Method | PSNR without added noise (dB) | SSIM | PSNR with added noise (dB) | SSIM |
| --- | ---: | ---: | ---: | ---: |
| Input | 27.888 | 0.7726 | 26.760 | 0.6423 |
| Standard | 29.361 | 0.8358 | 19.065 | 0.2233 |
| Threshold | 28.024 | 0.7753 | 26.728 | 0.6372 |
| Difference | 28.634 | 0.7925 | 24.412 | 0.4614 |
| Similarity | 28.742 | 0.8232 | 20.822 | 0.2727 |

Standard sharpening gave the highest average scores without added noise. With added noise, the threshold method performed best among the sharpened images. The noisy input still had slightly higher average scores.

## Files

- [experiment.py](experiment.py) implements the filters, spectral analysis, FFT check and image quality measurements.
- [figures.py](figures.py) generates the diagrams, spectral plot and comparison crops.
- [verify.py](verify.py) runs six groups of numerical checks after the experiment.
- [paper](paper/) contains the original [150 measurements](paper/runs.csv), [averages and timings](paper/summary.csv), [patch analysis](paper/spectrum.csv) and illustrations.

Each run writes new files to `results/` and `figures/`. It leaves `paper/` unchanged. The program saves full-size PNGs for the blur-only trial and the first noisy trial of each image. For example, `K02_1_Threshold.png` is the threshold result for the first noisy trial of the door. Timing varies by machine.

## Image source

Images 01–05 are from the [Kodak Lossless True Color Image Suite](https://r0k.us/graphics/kodak/) maintained by Rich Franzen. The original photographs are credited to Don Cochran (01–03), Bob Clemens (04) and Steve Kelly (05).
