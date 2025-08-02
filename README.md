# Dental Arch Curve Fitting and Analysis

This Python script provides a comprehensive tool for analyzing 3D dental models from STL files. It automatically processes a 3D mesh of a human jaw to identify the dental arch, detect the presence and absence of teeth, and visualize the results.

## Features

- **STL File Processing**: Loads and preprocesses 3D dental models in STL format.
- **Jaw Type Detection**: Automatically determines whether the model is an upper or lower jaw.
- **Occlusal Surface Extraction**: Identifies and isolates the biting surface of the teeth.
- **Dental Arch Fitting**: Fits a smooth curve to the dental arch using polynomial or B-spline methods.
- **Teeth and Gap Detection**: Locates individual teeth and identifies gaps where teeth are missing.
- **Dental Numbering**: Supports both Palmer and FDI numbering systems for identifying teeth.
- **Rich Visualization**: Generates a comprehensive plot showing:
    - A 3D view of the jaw mesh and fitted arch.
    - A top-down 2D view with tooth and gap labels.
    - A tooth presence map.
    - A confidence score chart for detected teeth.
- **Results Export**: Saves the detailed analysis, including tooth positions, confidence scores, and gap locations, to a text file.

## Requirements

The script requires the following Python libraries:

- `numpy`
- `open3d`
- `scipy`
- `scikit-learn`
- `matplotlib`

You can install them using pip:
```bash
pip install numpy open3d scipy scikit-learn matplotlib
```

## How It Works

The analysis process is performed by the `DentalArchProcessor` class and follows these steps:

1.  **Mesh Preprocessing**: The input STL file is loaded, and the mesh is cleaned by removing duplicate and degenerate components. The mesh is also smoothed to reduce noise.
2.  **Jaw Type Identification**: The script analyzes the orientation of the mesh vertices and normals to automatically classify the jaw as 'upper' or 'lower'.
3.  **Occlusal Surface Extraction**: Based on the jaw type, the script isolates the points corresponding to the occlusal (biting) surface.
4.  **Arch Curve Fitting**: A mathematical curve (polynomial by default) is fitted to the extracted occlusal points to represent the dental arch.
5.  **Tooth and Gap Detection**: The script divides the arch curve into segments corresponding to expected tooth positions. It then checks for the presence of mesh vertices near each segment to determine if a tooth is present or missing.
6.  **Visualization and Export**: The results are displayed in a detailed plot, and a summary report is saved to a text file.

## Methodology and Algorithms

The script employs several computational geometry and data analysis techniques:

-   **Mesh Preprocessing**: The initial mesh cleanup is performed using standard functions from the `open3d` library, including a **Laplacian smoothing** filter to reduce surface noise without significant volume shrinkage.

-   **Jaw Type Detection**: This is a heuristic-based algorithm that analyzes the global geometry and normal vectors of the mesh. It first identifies the primary axis of the jaw (typically the vertical axis). It then scores the mesh based on:
    -   The predominant direction of normal vectors in the middle region (occlusal surface). Upper jaws tend to have downward-facing normals (concave), while lower jaws have upward-facing normals (convex).
    -   The overall spread of the mesh at the top versus the bottom. An upper jaw is typically wider at the top (the opening of the "U" shape).

-   **Occlusal Surface Extraction**: A filtering process that selects vertices based on two criteria:
    1.  **Position**: Points must be within a certain height percentile, corresponding to the biting surface.
    2.  **Normal Vector**: The normals of the points must be oriented in the expected direction for a biting surface (e.g., upward for a lower jaw).

-   **Arch Curve Fitting**:
    -   **Polynomial Fitting**: The primary method uses `numpy.polyfit`. It sorts the 2D-projected occlusal points by their angle around a central point to correctly handle the U-shaped arch before fitting a polynomial curve.
    -   **B-Spline Fitting**: As a fallback, the script can use `scipy.interpolate.UnivariateSpline`. This method is more flexible and can capture complex arch shapes. It uses `DBSCAN` clustering to remove outliers before fitting.

-   **Tooth and Gap Detection**: This algorithm works by:
    1.  Dividing the fitted arch curve into a set number of segments (e.g., 16), each representing a potential tooth location.
    2.  For each segment, it calculates the average distance to the nearest vertices in the 3D mesh.
    3.  A segment is classified as a **tooth** if the average distance is below a threshold and the cluster of nearby points has a sufficient width.
    4.  If these conditions are not met, the segment is classified as a **gap**.
    5.  Tooth numbers (Palmer and FDI) are assigned based on the segment's index along the curve.

## Usage

To run the analysis on your own STL file, place the file in the `data/` directory and update the file path in `main.py`.

The main execution block in the script is set up to run an example analysis on a file named `jaw-bottom.stl` located in the `./data/` directory.

```python
if __name__ == "__main__":
    # Initialize processor with the path to your STL file
    processor = DentalArchProcessor("./data/your-jaw-file.stl")

    # Run the full analysis pipeline
    processor.preprocess_mesh()
    processor.extract_occlusal_surface()
    processor.fit_arch_curve_polynomial(degree=2)
    
    # Visualize results and export a report
    processor.visualize_results(numbering_system='palmer')
    processor.export_results(numbering_system='palmer')
```

Running the script will:
1.  Print the analysis steps to the console.
2.  Display a plot with the visualization of the results.
3.  Create a `dental_analysis_[jaw_type]_[numbering_system].txt` file with the detailed report.

## Output

### Visualization

The script generates a multi-panel plot that includes:
- **3D View**: Shows the original mesh, the extracted occlusal surface, the fitted arch curve, and the locations of detected teeth and gaps.
- **Top-Down View**: A 2D projection of the arch, making it easy to see the tooth numbering and bounding boxes.
- **Tooth Presence Map**: A bar chart indicating which teeth are present and which are missing.
- **Detection Confidence**: A bar chart showing the confidence score for each detected tooth.

### Report File

A `.txt` file is generated (e.g., `dental_analysis_upper_palmer.txt`) containing a structured summary of the analysis, including:
- Jaw type and numbering system used.
- A list of detected teeth with their 3D coordinates, confidence scores, and dimensions.
- A list of missing teeth with their expected positions and the reason for their absence (e.g., excessive distance to mesh).

## Known Issues

- **Hole Detection**: The current version of the script identifies missing teeth by analyzing the distance between the expected tooth position on the arch curve and the actual mesh. It does not yet perform a detailed analysis of the gum line in those areas to detect and measure the characteristics of the extraction site (i.e., the "hole"). Future development should include a feature to specifically identify and analyze these holes in the mesh where teeth have been extracted.
