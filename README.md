# LatticeView

[![Windows x64 download](https://img.shields.io/badge/Download-Windows_x64-5ED5DC?style=for-the-badge&labelColor=0B222C)](https://github.com/shahbazafzal2216/LatticeView/releases/download/v1.0.0-beta/LatticeView_v1.0.0_Windows_x64_Setup.exe)
[![Version 1.0.0 beta](https://img.shields.io/badge/v1.0.0-Beta-F63B99?style=for-the-badge&labelColor=0B222C)](https://github.com/shahbazafzal2216/LatticeView/releases/tag/v1.0.0-beta)

**[Official website · Lattice Research Network](https://connectlattice.net/)** · [Release notes](https://github.com/shahbazafzal2216/LatticeView/releases/tag/v1.0.0-beta) · [Report an issue](https://github.com/shahbazafzal2216/LatticeView/issues)

LatticeView is a Windows desktop application for exploring crystal structures in 3D. Open a CIF, build a supercell, measure local coordination, and compare a simulated powder X-ray diffraction pattern with experimental data.

## Install on Windows

1. [Download the Windows x64 installer](https://github.com/shahbazafzal2216/LatticeView/releases/download/v1.0.0-beta/LatticeView_v1.0.0_Windows_x64_Setup.exe) (156 MB). Choose the **.exe** file under **Assets** if you visit the release page.
2. Verify the file using the instructions below. The beta installer is unsigned.
3. Run the installer and open **LatticeView** from the Start menu.

The target platforms are 64-bit Windows 10 and 11 with OpenGL-compatible graphics. The installer bundles the Python runtime and scientific libraries.

<details>
<summary><strong>Verify the installer with SHA-256</strong></summary>

Open Command Prompt in the folder containing the downloaded installer and run

```cmd
certutil -hashfile "LatticeView_v1.0.0_Windows_x64_Setup.exe" SHA256
```

Compare the result with the SHA-256 digest GitHub displays for the **installer** in the [v1.0.0 Beta release](https://github.com/shahbazafzal2216/LatticeView/releases/tag/v1.0.0-beta).

```text
1b91b630f910c28c52fa911a7ef2426ee1a7092000811262639fdecbd095c9b2
```

If the values differ, do not run the file. You can also download [SHA256SUMS.txt](https://github.com/shahbazafzal2216/LatticeView/releases/download/v1.0.0-beta/SHA256SUMS.txt).

</details>

## Try the built-in AlN example

LatticeView opens with a four-site wurtzite aluminum nitride cell. Use it to see how periodic neighbors contribute to coordination.

1. Set **Repeat a**, **Repeat b**, and **Repeat c** to **2**, then select **Apply supercell**. The displayed structure should contain 32 sites.
2. Choose **Analysis → Coordination distribution** and enter a cutoff of **2.2 Å**. For this model, all 32 sites should have four nearest neighbors.
3. Choose **Publication → White publication preset**, then **Publication → Export PNG / TIFF** to save the view.

The coordination count includes neighbors across periodic boundaries. Some bonds appear cut off where they meet the displayed cell faces.

## Explore the tools

| Task | Where to start |
| --- | --- |
| Inspect a structure | **File** opens CIF, POSCAR, CONTCAR and XYZ files. XYZ files open as nonperiodic molecules. |
| Build a crystal model | **Construction** offers matrix transformations, primitive and conventional cells, slab terminations, aligned slab stacking and alloy substitution. |
| Examine symmetry and geometry | **Construction → Symmetry report** lists Wyckoff positions and equivalent sites. **Crystallography** displays Miller planes and interplanar spacings. |
| Analyze local structure | **Analysis** calculates distances, angles, dihedrals, coordination distributions and radial distribution functions. Export plotted data as CSV. |
| Compare diffraction patterns | **Diffraction → Powder XRD and comparison** overlays experimental data on a simulated pattern. Supply two numeric columns without a header, with 2θ in degrees followed by intensity. |
| Explore reciprocal space | **Diffraction** displays reciprocal lattice points and the first Brillouin zone using the 2π convention. |
| Save figures and projects | **Publication** exports PNG, TIFF, STL and OBJ files. **Project** saves structures and basic display settings as `.lvproj` files. Save camera presets separately. |

## Scientific scope

This beta is under validation. Check quantitative results against a reference structure before using them in a publication.

- **Coordination** depends on the distance cutoff. Choose it for the material and neighbor shell of interest.
- **Radial distribution functions** use bulk three-dimensional normalization. Vacuum regions in slab models change the average density and can distort the result.
- **Powder diffraction** uses idealized peak profiles. Preferred orientation in thin films can change measured intensities substantially.
- **Constructed structures** retain their input geometry unless edited. Alloy substitution and interface construction do not perform energy relaxation.

## Feedback

[Open a GitHub issue](https://github.com/shahbazafzal2216/LatticeView/issues) with your LatticeView version, Windows version, steps to reproduce the problem, and expected and observed results. For rendering issues, include the graphics card model. Use the built-in AlN example when possible so you can keep unpublished structures private.

Developed by **Shahbaz Afzal** · [connectlattice.net](https://connectlattice.net/)
