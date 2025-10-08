import os
from glob import glob
from typing import Optional
from typing_extensions import override

import cryojax.simulator as cxs
import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.dataset import RelionParticleParameterFile
from cryojax.io import read_atoms_from_pdb
from cryojax.rotations import SO3
from jaxtyping import PRNGKeyArray


def setup(num_images, path_to_pdb, path_to_starfile):
    @eqx.filter_vmap(in_axes=(0, None))
    def make_particle_parameters(key: PRNGKeyArray, config: cxs.BasicImageConfig):
        """Generate random parameters."""
        # Pose
        # ... instantiate rotations
        key, subkey = jax.random.split(
            key
        )  # split the key to use for the next random number
        rotation = SO3.sample_uniform(subkey)

        # ... now in-plane translation
        ny, nx = config.shape

        key, subkey = jax.random.split(key)  # do this everytime you use a key!!
        offset_in_angstroms = (
            jax.random.uniform(subkey, (2,), minval=-0.1, maxval=0.1)
            * jnp.asarray((nx, ny))
            / 2
            * config.pixel_size
        )
        # ... build the pose
        pose = cxs.EulerAnglePose.from_rotation_and_translation(
            rotation, offset_in_angstroms
        )

        # CTF Parameters
        # ... defocus
        key, subkey = jax.random.split(key)
        defocus_in_angstroms = jax.random.uniform(subkey, (), minval=10000, maxval=15000)
        # ... astigmatism
        key, subkey = jax.random.split(key)
        astigmatism_in_angstroms = jax.random.uniform(subkey, (), minval=0, maxval=100)
        key, subkey = jax.random.split(key)
        astigmatism_angle = jax.random.uniform(subkey, (), minval=0, maxval=jnp.pi)
        # Now non-random values
        spherical_aberration_in_mm = 2.7
        amplitude_contrast_ratio = 0.1
        # Build the CTF
        transfer_theory = cxs.ContrastTransferTheory(
            ctf=cxs.AstigmaticCTF(
                defocus_in_angstroms=defocus_in_angstroms,
                astigmatism_in_angstroms=astigmatism_in_angstroms,
                astigmatism_angle=astigmatism_angle,
                spherical_aberration_in_mm=spherical_aberration_in_mm,
            ),
            amplitude_contrast_ratio=amplitude_contrast_ratio,
        )

        return {
            "image_config": config,
            "pose": pose,
            "transfer_theory": transfer_theory,
        }

    # Generate particle parameters. First, the image config
    pad_options = dict(shape=(200, 200))

    config = cxs.BasicImageConfig(
        shape=(150, 150),
        pixel_size=2.0,
        voltage_in_kilovolts=300.0,
        pad_options=pad_options,
    )
    # ... RNG keys
    keys = jax.random.split(jax.random.key(0), num_images)
    # ... make parameters
    particle_parameters = make_particle_parameters(keys, config)

    if path_to_starfile is not None:
        parameter_file = RelionParticleParameterFile(
            path_to_starfile=path_to_starfile,
            mode="w",  # writing mode!
            exists_ok=True,  # in case the file already exists
            broadcasts_image_config=True,
            pad_options=pad_options,
        )
        parameter_file.append(particle_parameters)

    else:
        parameter_file = None

    if path_to_pdb is not None:
        atom_positions, atom_types, b_factors = read_atoms_from_pdb(
            path_to_pdb,
            center=True,
            loads_b_factors=True,
            selection_string="name CA",  # C-Alphas for simplicity
        )
        scattering_parameters = cxs.PengScatteringFactorParameters(atom_types)
        volume_gmm = cxs.PengAtomicVolume.from_tabulated_parameters(
            atom_positions,
            scattering_parameters,
            extra_b_factors=b_factors,
        )

        real_voxel_grid = volume_gmm.to_real_voxel_grid(
            shape=(150, 150, 150), voxel_size=1.0
        )
        volume_fourier_grid = cxs.FourierVoxelGridVolume.from_real_voxel_grid(
            real_voxel_grid, pad_scale=2
        )
    else:
        volume_gmm = None
        volume_fourier_grid = None

    return particle_parameters, parameter_file, volume_gmm, volume_fourier_grid


@eqx.filter_vmap(
    in_axes=(
        eqx.if_array(0),
        eqx.if_array(0),
        eqx.if_array(0),
        None,
        0,
        None,
        0,
        0,
    )
)
def simulate_image_vmap(
    image_config,
    pose,
    transfer_theory,
    potential,
    conformation,
    volume_integrator,
    snr,
    snr_rng_key,
):
    potential = potential.compute_representation(conformation=conformation)
    image_model = cxs.make_image_model(
        volume_parametrization=potential,
        image_config=image_config,
        pose=pose,
        transfer_theory=transfer_theory,
        volume_integrator=volume_integrator,
    )
    noise_model = cxs.UncorrelatedGaussianNoiseModel(
        image_model,
        variance=1.0,
        signal_scale_factor=jnp.sqrt(snr),
    )
    return noise_model.sample(snr_rng_key)


class DiscreteConformationEnsemble(cxs.AbstractVolumeParametrization):
    """Discrete conformational heterogeneity."""

    conformational_space: tuple[cxs.AbstractVolumeRepresentation, ...]

    def __init__(
        self,
        conformational_space: tuple[cxs.AbstractVolumeRepresentation, ...],
    ):
        self.conformational_space = conformational_space

    @override
    def compute_representation(
        self,
        rng_key: Optional[PRNGKeyArray] = None,
        conformation: Optional[int] = None,
    ) -> cxs.AbstractVolumeRepresentation:
        assert 0 <= conformation < len(self.conformational_space)
        funcs = [
            lambda i=i: self.conformational_space[i]
            for i in range(len(self.conformational_space))
        ]
        volume = jax.lax.switch(conformation, funcs)
        return volume


def make_conformational_space(paths_to_pdb: list[str]):
    """Instantiate a `DiscreteConformationSampler`
    simply given multiple paths to PDB files.
    """
    for path_to_pdb in paths_to_pdb:
        atom_positions, atom_types, b_factors = read_atoms_from_pdb(
            path_to_pdb,
            center=True,
            loads_b_factors=True,
            selection_string="name CA",  # C-Alphas for simplicity
        )
        scattering_parameters = cxs.PengScatteringFactorParameters(atom_types)
        yield cxs.PengAtomicVolume.from_tabulated_parameters(
            atom_positions,
            scattering_parameters,
            extra_b_factors=b_factors,
        )


if __name__ == "__main__":
    wdir = "/Users/gw/repos/cryojax/docs/examples/"
    pdb_dir = "/Users/gw/Downloads/200structures-6uiw/"
    paths_to_pdb = sorted(glob(os.path.join(pdb_dir, "*.pdb")))[:7]
    print(f"Found {len(paths_to_pdb)} PDB files.")

    conformational_space = tuple(make_conformational_space(paths_to_pdb))
    print(f"Made conformational space with {len(conformational_space)} states.")

    ensemble = DiscreteConformationEnsemble(
        conformational_space=conformational_space,
    )
    print("Ensemble:", ensemble)
    print(
        "First conformation atom positions:",
        ensemble.compute_representation(conformation=0).atom_positions,
    )
    print(
        "Second conformation atom positions:",
        ensemble.compute_representation(conformation=1).atom_positions,
    )

    path_to_pdb = None  # wdir + "data/thyroglobulin_initial.pdb"
    path_to_starfile = None  # wdir + "outputs/particles.star"
    num_images = 7
    particle_parameters, parameter_file, volume_gmm, volume_fourier_grid = setup(
        num_images, path_to_pdb, path_to_starfile
    )
    conformation = jax.random.randint(
        jax.random.key(42), (num_images,), minval=0, maxval=len(conformational_space)
    )
    print("Conformations:", conformation)

    image_config, pose, transfer_theory = (
        particle_parameters["image_config"],
        particle_parameters["pose"],
        particle_parameters["transfer_theory"],
    )
    rng_keys = jax.random.split(jax.random.key(1234), num_images)
    snr = jax.random.uniform(
        jax.random.key(5678), minval=0.01, maxval=0.1, shape=(num_images,)
    )

    images = simulate_image_vmap(
        image_config,
        pose,
        transfer_theory,
        ensemble,
        conformation,
        cxs.GaussianMixtureProjection(),
        snr,
        rng_keys,
    )
    print("Simulated images shape:", images.shape)
