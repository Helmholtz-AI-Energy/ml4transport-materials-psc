import sys
from collections.abc import Callable
from typing import Literal, overload

import numpy as np
from sklearn.gaussian_process.kernels import Kernel


def total_dist(
    x1: np.ndarray,
    x2: np.ndarray,
    gamma_fp: float,
    gamma_mol: float,
    gamma_type: float,
    gamma_arch: float,
    gamma_dft: float,
    gamma_dope: float,
    xcols_fp: list[str],
    xcols_mol: list[str],
    xcols_type: list[str],
    xcols_arch: list[str],
    xcols_dft: list[str],
    xcols_dope: list[str],
) -> float:
    """
    Calculate the distance used to weight neighbors in HTM kNN.

    Parameters
    ----------
    x1 : np.ndarray
        First one-dimensional feature vector.
    x2 : np.ndarray
        Second one-dimensional feature vector.
    gamma_fp : float
        Weight of the fingerprint distance.
    gamma_mol : float
        Weight of the structural descriptor distance.
    gamma_type : float
        Weight of the perovskite-family distance.
    gamma_arch : float
        Weight of the device-architecture distance.
    gamma_dft : float
        Weight of the electronic descriptor distance.
    gamma_dope : float
        Weight of the additive distance.
    xcols_fp : list[str]
        Fingerprint column names retained for the metric interface. The
        fingerprint length is inferred from the feature vector.
    xcols_mol : list[str]
        Structural descriptor column names, in feature order.
    xcols_type : list[str]
        One-hot perovskite-family column names.
    xcols_arch : list[str]
        One-hot device-architecture column names.
    xcols_dft : list[str]
        Electronic descriptor column names, in feature order.
    xcols_dope : list[str]
        Binary additive column names.

    Returns
    -------
    float
        Weighted Tanimoto and Euclidean distance used by kNN.
    """
    # sanity check
    if x1.ndim != 1 or x2.ndim != 1:
        print("ERROR: Custom metric was expecting 1D vectors!")
        sys.exit()
    # All remaining columns belong to the fingerprint block.
    fingerprint_length = len(x1) - sum(
        len(columns)
        for columns in (xcols_mol, xcols_type, xcols_arch, xcols_dft, xcols_dope)
    )
    # Fingerprint Distance
    x1_fp = x1[0:fingerprint_length]
    x2_fp = x2[0:fingerprint_length]
    d_fp = tanimoto_dist(x1_fp, x2_fp)
    # Molecular Descriptors Distance
    x1_mol = x1[fingerprint_length : fingerprint_length + len(xcols_mol)]
    x2_mol = x2[fingerprint_length : fingerprint_length + len(xcols_mol)]
    d_mol = np.linalg.norm(x1_mol - x2_mol)
    # Perovskite Type Distance
    x1_type = x1[
        fingerprint_length + len(xcols_mol) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
    ]
    x2_type = x2[
        fingerprint_length + len(xcols_mol) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
    ]
    d_type = np.linalg.norm(x1_type - x2_type)
    # Perovskite Type Distance
    x1_arch = x1[
        fingerprint_length + len(xcols_mol) + len(xcols_type) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
    ]
    x2_arch = x2[
        fingerprint_length + len(xcols_mol) + len(xcols_type) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
    ]
    d_arch = np.linalg.norm(x1_arch - x2_arch)
    # DFT Descriptors Distance
    x1_dft = x1[
        fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
        + len(xcols_dft)
    ]
    x2_dft = x2[
        fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
        + len(xcols_dft)
    ]
    d_dft = np.linalg.norm(x1_dft - x2_dft)
    # Dopant Distance
    x1_dope = x1[
        fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
        + len(xcols_dft) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
        + len(xcols_dft)
        + len(xcols_dope)
    ]
    x2_dope = x2[
        fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
        + len(xcols_dft) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
        + len(xcols_dft)
        + len(xcols_dope)
    ]
    d_dope = np.linalg.norm(x1_dope - x2_dope)
    # Total Distance
    distance = (
        gamma_fp * d_fp
        + gamma_mol * d_mol
        + gamma_type * d_type
        + gamma_arch * d_arch
        + gamma_dft * d_dft
        + gamma_dope * d_dope
    )
    print(
        "TEST distances:",
        d_fp,
        d_mol,
        d_type,
        d_arch,
        d_dft,
        d_dope,
        ". Total:",
        distance,
    )
    return distance


def tanimoto_dist(x1: np.ndarray, x2: np.ndarray) -> float:
    """
    Calculate one minus Tanimoto similarity for two fingerprint vectors.

    Parameters
    ----------
    x1 : np.ndarray
        First one-dimensional feature vector.
    x2 : np.ndarray
        Second one-dimensional feature vector.

    Returns
    -------
    float
        One minus Tanimoto similarity. The denominator is zero when both
        fingerprints are empty, so the distance is undefined in that case.
    """
    similarity = (np.dot(np.transpose(x1), x2)) / (
        np.dot(np.transpose(x1), x1)
        + np.dot(np.transpose(x2), x2)
        - np.dot(np.transpose(x1), x2)
    )
    distance = 1 - similarity
    return distance


def build_krr_kernel(*, psd: bool = False) -> Callable[..., float]:
    """
    Build the HTM product kernel.

    Parameters
    ----------
    psd : bool, optional
        Use exp(-gamma * (1 - Tanimoto)) for the fingerprint block. For binary
        fingerprints and nonnegative block weights this makes the product
        positive semidefinite. The default retains the published squared
        Tanimoto distance for reproduction.

    Returns
    -------
    Callable[..., float]
        Kernel callable accepted by scikit-learn KernelRidge.
    """

    def krr_kernel(
        x1: np.ndarray,
        x2: np.ndarray,
        gamma_fp: float,
        gamma_mol: float,
        gamma_type: float,
        gamma_arch: float,
        gamma_dft: float,
        gamma_dope: float,
        xcols_fp: list[str],
        xcols_mol: list[str],
        xcols_type: list[str],
        xcols_arch: list[str],
        xcols_dft: list[str],
        xcols_dope: list[str],
    ) -> float:
        """
        Calculate a product of exponential feature-block similarities.

        Parameters
        ----------
        x1 : np.ndarray
            First one-dimensional feature vector.
        x2 : np.ndarray
            Second one-dimensional feature vector.
        gamma_fp : float
            Weight of the fp feature block; zero disables its kernel factor.
        gamma_mol : float
            Weight of the mol feature block; zero disables its kernel factor.
        gamma_type : float
            Weight of the type feature block; zero disables its kernel factor.
        gamma_arch : float
            Weight of the arch feature block; zero disables its kernel factor.
        gamma_dft : float
            Weight of the dft feature block; zero disables its kernel factor.
        gamma_dope : float
            Weight of the dope feature block; zero disables its kernel factor.
        xcols_fp : list[str]
            Fingerprint column names retained for the kernel interface. The
            fingerprint length is inferred from the feature vector.
        xcols_mol : list[str]
            Structural descriptor column names, in feature order.
        xcols_type : list[str]
            One-hot perovskite-family column names.
        xcols_arch : list[str]
            One-hot device-architecture column names.
        xcols_dft : list[str]
            Electronic descriptor column names, in feature order.
        xcols_dope : list[str]
            Binary additive column names.

        Returns
        -------
        float
            Kernel value; disabled blocks contribute a factor of one.
        """
        # sanity check
        if x1.ndim != 1 or x2.ndim != 1:
            print("ERROR: KRR kernel was expecting 1D vectors!")
            sys.exit()
        # All remaining columns belong to the fingerprint block.
        fingerprint_length = len(x1) - sum(
            len(columns)
            for columns in (xcols_mol, xcols_type, xcols_arch, xcols_dft, xcols_dope)
        )
        # Fingerprint Distance
        x1_fp = x1[0:fingerprint_length]
        x2_fp = x2[0:fingerprint_length]
        # Molecular Descriptors Distance
        x1_mol = x1[fingerprint_length : fingerprint_length + len(xcols_mol)]
        x2_mol = x2[fingerprint_length : fingerprint_length + len(xcols_mol)]
        # Perovskite Type Distance
        x1_type = x1[
            fingerprint_length + len(xcols_mol) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
        ]
        x2_type = x2[
            fingerprint_length + len(xcols_mol) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
        ]
        # Perovskite Type Distance
        x1_arch = x1[
            fingerprint_length + len(xcols_mol) + len(xcols_type) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
        ]
        x2_arch = x2[
            fingerprint_length + len(xcols_mol) + len(xcols_type) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
        ]
        # DFT Descriptors Distance
        x1_dft = x1[
            fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
            + len(xcols_dft)
        ]
        x2_dft = x2[
            fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
            + len(xcols_dft)
        ]
        # Dopant Distance
        x1_dope = x1[
            fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
            + len(xcols_dft) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
            + len(xcols_dft)
            + len(xcols_dope)
        ]
        x2_dope = x2[
            fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
            + len(xcols_dft) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
            + len(xcols_dft)
            + len(xcols_dope)
        ]
        # initialize kernel values
        k_fp = 1.0
        k_mol = 1.0
        k_type = 1.0
        k_arch = 1.0
        k_dft = 1.0
        k_dope = 1.0
        # calculate Tanimoto kernel
        if gamma_fp != 0:
            if psd and not (x1_fp.any() or x2_fp.any()):
                d_fp = 0.0  # Two empty fingerprints represent the same bit set.
            else:
                d_fp = tanimoto_dist(x1_fp, x2_fp)
            k_fp = np.exp(-gamma_fp * (d_fp if psd else d_fp**2))
        # calculate Molecular kernel
        if gamma_mol != 0:
            d_mol = np.linalg.norm(x1_mol - x2_mol)
            k_mol = np.exp(-gamma_mol * (d_mol) ** 2)
        # calculate Type kernel
        if gamma_type != 0:
            d_type = np.linalg.norm(x1_type - x2_type)
            k_type = np.exp(-gamma_type * (d_type) ** 2)
        # calculate Arch kernel
        if gamma_arch != 0:
            d_arch = np.linalg.norm(x1_arch - x2_arch)
            k_arch = np.exp(-gamma_arch * (d_arch) ** 2)
        # calculate DFT kernel
        if gamma_dft != 0:
            d_dft = np.linalg.norm(x1_dft - x2_dft)
            k_dft = np.exp(-gamma_dft * (d_dft) ** 2)
        # calculate Dope kernel
        if gamma_dope != 0:
            d_dope = np.linalg.norm(x1_dope - x2_dope)
            k_dope = np.exp(-gamma_dope * (d_dope) ** 2)
        # total kernel
        kernel_value = k_fp * k_mol * k_type * k_arch * k_dft * k_dope
        return kernel_value

    return krr_kernel


class HTMCovariance(Kernel):
    """
    Expose the fixed HTM pairwise covariance through the GP kernel API.
    """

    def __init__(self, parameters: dict[str, float | list[str]]) -> None:
        self.parameters = parameters

    @overload
    def __call__(
        self,
        x: np.ndarray,
        y: np.ndarray | None = None,
        eval_gradient: Literal[False] = False,
    ) -> np.ndarray: ...

    @overload
    def __call__(
        self,
        x: np.ndarray,
        y: np.ndarray | None = None,
        eval_gradient: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]: ...

    def __call__(
        self,
        x: np.ndarray,
        y: np.ndarray | None = None,
        eval_gradient: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """
        Evaluate the fixed PSD kernel between two device matrices.

        Parameters
        ----------
        x : np.ndarray
            Device features with one row per device.
        y : np.ndarray | None, optional
            Second feature matrix. None uses `x` on both axes.
        eval_gradient : bool, optional
            Include a gradient array for scikit-learn's kernel interface.

        Returns
        -------
        np.ndarray | tuple[np.ndarray, np.ndarray]
            Kernel matrix with one row per device in `x`. When requested,
            the gradient has an empty final axis because the kernel is fixed.
        """
        pairwise = build_krr_kernel(psd=True)
        gram = np.array(
            [
                [pairwise(a, b, **self.parameters) for b in (x if y is None else y)]
                for a in x
            ]
        )
        if eval_gradient:
            return gram, np.empty((*gram.shape, 0))
        return gram

    def diag(self, x: np.ndarray) -> np.ndarray:
        """
        Return self-covariances for the given devices.

        Parameters
        ----------
        x : np.ndarray
            Device features with one row per device.

        Returns
        -------
        np.ndarray
            One unit self-covariance per device.
        """
        return np.ones(len(x))

    def is_stationary(self) -> bool:
        """
        Indicate that Tanimoto similarity depends on the absolute inputs.
        """
        return False
