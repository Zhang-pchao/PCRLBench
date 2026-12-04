# Repair the volume diagnostic for an axisymmetric VOF field

Edit `/workspace/volume.py`. Each meridional cell supplies its axial z and radial r intervals in metres, with r ≥ 0, and a phase label gas, liquid or cut. Cells are nonoverlapping. For cut cells the reconstructed gas is the part satisfying a*z+b*r ≤ c for the supplied plane [a,b,c]. Coefficients may have either sign. Integrate the physical gas volume in m³, including the cylindrical measure 2πr exactly once. Return zero for an empty gas region. Honor each cell's own extents. Report a finite volume within 2e−9 relative error (absolute floor 1e−30 m³) of the reconstructed geometry.

The public example gives a cylinder with volume π m³. Run `python /opt/pcrl/driver.py /workspace/volume.py < /opt/pcrl/example.json`. The task changes only the diagnostic; evolution equations and departure judgments lie outside the interface.
