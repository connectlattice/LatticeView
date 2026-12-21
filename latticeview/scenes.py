"""Independent rigid-body phase transforms, preserving lattice geometry."""
import numpy as np
from scipy.spatial.transform import Rotation

def place_points(points, angles, translation):
    """Extrinsic x,y,z Euler rotations in degrees about Cartesian origin, then translation (Å)."""
    p,a,t=np.asarray(points,float),np.asarray(angles,float),np.asarray(translation,float)
    if p.shape[-1:]!=(3,) or a.shape!=(3,) or t.shape!=(3,) or not all(np.isfinite(v).all() for v in (p,a,t)):
        raise ValueError("Require finite coordinates, three Euler angles and three translations.")
    return Rotation.from_euler("xyz",a,degrees=True).apply(p.reshape(-1,3)).reshape(p.shape)+t
