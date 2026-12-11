import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import itk
import numpy as np
import torch
from tqdm import tqdm

from src.fft_module import fft2c, ifft2c
from src.m4raw.loader import load_subject

# Rigid 3D registration of every repetition to one fixed repetition (elastix, parameters in one file).
# Per scan: the transform is fit on the magnitude volume of the single-coil (_cc) image, then applied to its real and
# imaginary parts; the warped complex image goes back to k-space. The fixed repetition is copied unchanged.
# Script: folder (e.g. data/multicoil_test_cc) -> folder_reg, same layout and names as the input:
#   kspace (slices, 1, H, W), euler (6,) elastix EulerTransform parameters (rx, ry, rz in rad, tx, ty, tz in mm; zeros
#   for the fixed repetition), ismrmrd_header, patient_id / acquisition attrs, fixed_repetition attr
# Usage: python -m src.m4raw.register data/multicoil_test_cc configs/elastix_m4raw.txt --fixed 3


def spacing(header):
    # (W, H, slices) voxel size in mm, itk's (x, y, z) order. Readout (ismrmrd x) is H, phase encode (y) is W.
    ns = {"m": "http://www.ismrm.org/ISMRMRD"}
    enc = ET.fromstring(header).find("m:encoding", ns)
    fov = enc.find("m:encodedSpace/m:fieldOfView_mm", ns)
    matrix = enc.find("m:encodedSpace/m:matrixSize", ns)
    readout = float(fov.find("m:x", ns).text) / int(matrix.find("m:x", ns).text)
    pe = float(fov.find("m:y", ns).text) / int(matrix.find("m:y", ns).text)
    return pe, readout, float(enc.find("m:spacingBetweenSlices", ns).text)


def to_itk(volume, voxel):
    # (slices, H, W) numpy -> itk image with the voxel size
    image = itk.image_from_array(np.ascontiguousarray(volume, dtype=np.float32))
    image.SetSpacing(voxel)
    return image


def register(fixed, moving, voxel, params):
    # fixed, moving: (slices, H, W) complex. Returns moving warped onto fixed (complex) and the 6 Euler parameters.
    _, transform = itk.elastix_registration_method(to_itk(fixed.abs(), voxel), to_itk(moving.abs(), voxel),
                                                   parameter_object=params, log_to_console=False)
    real, imag = [itk.array_from_image(itk.transformix_filter(to_itk(part, voxel), transform))
                  for part in (moving.real, moving.imag)]
    euler = np.array(transform.GetParameter(0, "TransformParameters"), dtype=np.float64)
    return torch.complex(torch.from_numpy(real), torch.from_numpy(imag)), euler


def register_subject(src, dst, params, fixed_rep):
    for scan in load_subject(src).scans.values():
        images = ifft2c(scan.kspace[:, :, 0])  # (repetitions, slices, H, W) single coil
        for rep in range(1, len(images) + 1):
            path = src / f"{scan.name}{rep:02d}.h5"
            with h5py.File(path, "r") as f:
                header = f["ismrmrd_header"][()]
                attrs = {key: f.attrs[key] for key in ("patient_id", "acquisition")}
            if rep == fixed_rep:
                kspace, euler = scan.kspace[rep - 1], np.zeros(6)
            else:
                warped, euler = register(images[fixed_rep - 1], images[rep - 1], spacing(header), params)
                kspace = fft2c(warped.to(images.dtype))[:, None]
            (dst / path.parent.name).mkdir(parents=True, exist_ok=True)
            with h5py.File(dst / path.parent.name / path.name, "w") as f:
                f["kspace"] = kspace.numpy()
                f["euler"] = euler
                f["ismrmrd_header"] = header
                f.attrs.update(attrs)
                f.attrs["fixed_repetition"] = fixed_rep


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")  # single-coil folder, one subfolder per subject
    parser.add_argument("params")  # elastix parameter file
    parser.add_argument("--fixed", type=int, required=True)  # repetition everything is registered to (1-based)
    args = parser.parse_args()
    params = itk.ParameterObject.New()
    params.AddParameterFile(args.params)
    folder = Path(args.folder)
    for subject in tqdm(sorted(folder.iterdir())):
        register_subject(subject, folder.with_name(folder.name + "_reg"), params, args.fixed)
