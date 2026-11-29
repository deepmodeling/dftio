"""Regression cases for OpenMX formats and spin-dependent exports."""

import os
import pickle
import re

import ase
import ase.io
import lmdb
import numpy as np
import pytest
from scipy.linalg import block_diag

from dftio.constants import Bohr2Ang, Harte2eV, OPENMX2DFTIO
from dftio.data import _keys
from dftio.io.openmx.openmx_parser import OpenmxParser
from dftio.plot.plot_eigs import BandPlot


def make_calculation(directory, spin=3, version=3, species=None):
    if species is None:
        species = [("C", "C", "p1", [1]), ("O", "O", "s1p1", [0, 1])]
    directory.mkdir()
    elements = [item[1] for item in species]
    ase.io.write(directory / "cell.cif", ase.Atoms(elements[::-1],
                 positions=np.zeros((len(elements), 3)), cell=np.eye(3) * 4, pbc=True))
    definitions = "".join(f"{label} {element}6.0-{shells} {element}_PBE\n"
                          for label, element, shells, _ in species)
    sites = "".join(f"{i+1} {item[0]} 0 0 0\n" for i, item in enumerate(species))
    (directory / "cell.out").write_text(
        "MD.Type nomd\nscf.SpinPolarization "
        + {0: "off", 1: "on", 3: "nc"}[spin]
        + f"\nSpecies.Number {len(species)}\n<Definition.of.Atomic.Species\n"
        + definitions + "Definition.of.Atomic.Species>\n"
        + "Fractional coordinates of the final structure\n\n\n\n" + sites
    )
    sizes = [sum(2*l+1 for l in item[3]) for item in species]
    count = len(sizes)

    def matrix(component):
        return [[np.arange(ni*nj, dtype=float).reshape(ni, nj) + 10*(component+1)
                 for nj in sizes] for ni in sizes]

    raw = {"Hk": [matrix(s) for s in range(spin+1)],
           "iHk": [matrix(s+4) for s in range(3)] if spin == 3 else None,
           "OLP": matrix(7), "DM": [matrix(s+8) for s in range(spin+1)],
           "iDM": [matrix(s+12) for s in range(2)]}
    with (directory / "cell.scfout").open("wb") as stream:
        def ints(values):
            np.asarray(values, dtype=np.int32).tofile(stream)

        def doubles(values):
            np.asarray(values, dtype=np.float64).tofile(stream)

        def matrices(components):
            for component in components:
                for neighbors in component:
                    for block in neighbors:
                        doubles(block)

        ints([count, version*4+spin, count, 0, 0, 0, 0])
        doubles([0, 0, 0, 0])
        ints([0, 0, 0, 0])
        ints(sizes)
        ints([count-1]*count)
        ints(np.tile(np.arange(1, count+1), (count, 1)))
        ints(np.zeros((count, count)))
        doubles(np.column_stack((np.zeros(3), np.eye(3)*4)))
        doubles(np.column_stack((np.zeros(3), np.eye(3))))
        doubles(np.column_stack((np.zeros(count), np.arange(count*3).reshape(count, 3))))
        matrices(raw["Hk"])
        if spin == 3:
            matrices(raw["iHk"])
        matrices([raw["OLP"]])
        matrices([matrix(0)]*3)  # momentum overlaps, order_max = 0
        matrices(raw["DM"])
        matrices(raw["iDM"])
    return directory, raw


def parser_for(path, **kwargs):
    return OpenmxParser(root=[str(path)], prefix="", **kwargs)


def test_lowercase_static_mode_and_scf_site_order(tmp_path):
    path, _ = make_calculation(tmp_path / "calc")
    parser = parser_for(path)
    assert len(parser) == 1
    assert parser.get_mode(0) == "Nomd"
    structure = parser.get_structure(0)
    np.testing.assert_array_equal(structure[_keys.ATOMIC_NUMBERS_KEY], [6, 8])
    np.testing.assert_allclose(structure[_keys.POSITIONS_KEY][0],
                               np.arange(6).reshape(2, 3)*Bohr2Ang, rtol=1e-6)


@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("kind", ["hamiltonian", "density_matrix"])
def test_soc_blocks_keep_rows_and_transform_once(tmp_path, precision, kind):
    path, raw = make_calculation(tmp_path / "calc")
    parser = parser_for(path, precision=precision)
    ham, _, dm = parser.get_blocks(0, hamiltonian=True, density_matrix=True)
    blocks = ham[0] if kind == "hamiltonian" else dm[0]
    real = raw["Hk"] if kind == "hamiltonian" else raw["DM"]
    imag = raw["iHk"] if kind == "hamiltonian" else raw["iDM"]
    orbital_types = [[1], [0, 1]]
    for i in range(2):
        for j in range(2):
            upper = real[2][i][j] + 1j*real[3][i][j]
            reverse = real[2][j][i] + 1j*real[3][j][i]
            if kind == "hamiltonian":
                upper += 1j*imag[2][i][j]
                reverse += 1j*imag[2][j][i]
            source = np.block([[real[0][i][j]+1j*imag[0][i][j], upper],
                               [reverse.conj().T, real[1][i][j]+1j*imag[1][i][j]]])
            left = block_diag(*(OPENMX2DFTIO[l] for l in orbital_types[i]*2))
            right = block_diag(*(OPENMX2DFTIO[l] for l in orbital_types[j]*2))
            expected = left @ source @ right.T
            if kind == "hamiltonian":
                expected *= Harte2eV
            np.testing.assert_array_equal(blocks[f"{i}_{j}_0_0_0"], expected)
    assert parser.check_blocks(0, hamiltonian=True, density_matrix=True)
    repeated, _, _ = parser.get_blocks(0, hamiltonian=True)
    if kind == "hamiltonian":
        for key in blocks:
            np.testing.assert_array_equal(repeated[0][key], blocks[key])


def test_structure_read_does_not_allocate_matrices(tmp_path, monkeypatch):
    path, _ = make_calculation(tmp_path / "calc")
    parser = parser_for(path)
    original = parser._read_matrix_in_mixed_matrix

    def unexpected(*args, **kwargs):
        pytest.fail("Structure-only reading allocated matrix arrays")

    monkeypatch.setattr(parser, "_read_matrix_in_mixed_matrix", unexpected)
    parser.get_structure(0)
    assert parser.get_basis(0) == {"C": "1p", "O": "1s1p"}
    assert parser._cache_data["Hk"] is None
    monkeypatch.setattr(parser, "_read_matrix_in_mixed_matrix", original)
    assert parser.get_blocks(0)[0][0]


@pytest.mark.parametrize("version", [0, 1, 2, 4])
def test_reject_unsupported_scfout_versions(tmp_path, version):
    path, _ = make_calculation(tmp_path / "calc", version=version)
    with pytest.raises(ValueError, match="version"):
        parser_for(path).get_structure(0)


def test_collinear_matrix_preserves_both_spins(tmp_path):
    path, raw = make_calculation(tmp_path / "calc", spin=1)
    parser = parser_for(path)
    ham, _, dm = parser.get_blocks(0, hamiltonian=True, density_matrix=True)
    transform = block_diag(OPENMX2DFTIO[1], OPENMX2DFTIO[1])
    for frames, components, factor in [(ham, raw["Hk"], Harte2eV), (dm, raw["DM"], 1)]:
        source = block_diag(components[0][0][0], components[1][0][0])
        expected = (transform @ source @ transform.T).astype(parser.real_dtype)*factor
        np.testing.assert_array_equal(frames[0]["0_0_0_0_0"], expected)


def test_species_labels_and_contracted_shells(tmp_path):
    species = [("H1", "H", "s1>1p2>2", [0, 1, 1])]
    path, _ = make_calculation(tmp_path / "calc", spin=0, species=species)
    parser = parser_for(path)
    assert parser.get_basis(0) == {"H": "1s2p"}
    assert parser.get_blocks(0)[0][0]["0_0_0_0_0"].shape == (7, 7)


def test_reject_different_bases_for_same_element(tmp_path):
    species = [("H1", "H", "s1", [0]), ("H2", "H", "s2", [0, 0])]
    path, _ = make_calculation(tmp_path / "calc", spin=0, species=species)
    with pytest.raises(ValueError, match="different bases"):
        parser_for(path).get_basis(0)


@pytest.mark.parametrize("spin", ["off", "on", "nc"])
@pytest.mark.parametrize("solver", ["Band", "Cluster"])
def test_scf_eigenvalue_formats_and_spin_axes(tmp_path, spin, solver):
    path, _ = make_calculation(tmp_path / "calc", spin=0)
    output = path / "cell.out"
    heading = "of" if solver == "Band" else "for"
    prefix = "kloop= 1\nk1= 0.25 k2= 0.0 k3= 0.0\n\n" if solver == "Band" else "Eigenvalues\n Up-spin Down-spin\n"
    rows = "1 1.0 3.0\n2 2.0 4.0\n" if spin != "nc" else "1 1.0\n2 2.0\n"
    text = re.sub(r"scf.SpinPolarization \w+", f"scf.SpinPolarization {spin}", output.read_text())
    output.write_text(text + f"scf.EigenvalueSolver {solver}\nBand.dispersion off\n"
                      + f"Eigenvalues (Hartree) {heading} SCF KS-eq.\n" + prefix + rows + "\n")
    parser = parser_for(path)
    result = parser.get_eigenvalue(0)
    expected = np.array([[[1., 2.], [3., 4.]]]).transpose(1, 0, 2)[None] if spin == "on" else np.array([[[1., 2.]]])
    np.testing.assert_array_equal(result[_keys.ENERGY_EIGENVALUE_KEY], expected.astype(np.float32)*np.float32(Harte2eV))
    assert parser.check_eigenvalue(0, result)


def test_missing_kloop_raises_at_eof(tmp_path):
    path, _ = make_calculation(tmp_path / "calc", spin=0)
    output = path / "cell.out"
    output.write_text(output.read_text() + "Eigenvalues (Hartree) of SCF KS-eq.\ntruncated\n")
    with pytest.raises(ValueError, match="kloop"):
        parser_for(path).get_eigenvalue(0)


def test_band_keyword_order_and_lmdb_spin_roundtrip(tmp_path):
    path, _ = make_calculation(tmp_path / "calc", spin=1)
    output = path / "cell.out"
    output.write_text("Band.dispersion on\nBand.Nkpath 1\n<Band.kpath\n"
                      + output.read_text() + "scf.EigenvalueSolver Band\n")
    (path / "cell.Band").write_text("2 1\nlattice\n1\npath\n2 0 0 0\n1 2\n2 0 0 0\n3 4\n")
    parser = parser_for(path)
    result = parser.get_eigenvalue(0)
    assert result[_keys.ENERGY_EIGENVALUE_KEY].shape == (1, 2, 1, 2)
    outroot = tmp_path / "export"
    parser.write(0, str(outroot), "lmdb", True, False, False, False, 0)
    with lmdb.open(str(outroot / f"data.{os.getpid()}.lmdb"), readonly=True, lock=False) as env:
        with env.begin() as txn:
            assert txn.stat()["entries"] == 1
            frame = pickle.loads(txn.get((0).to_bytes(4, "big")))
    np.testing.assert_array_equal(frame[_keys.ENERGY_EIGENVALUE_KEY], result[_keys.ENERGY_EIGENVALUE_KEY][0])
    parser.write(0, str(outroot), "dat", True, False, False, False, 0)
    plot = BandPlot(str(outroot / "CO.0"))
    plot.load_dat()
    assert plot.eigs.shape == (1, 4)


def test_band_dispersion_off_does_not_read_band_file(tmp_path):
    path, _ = make_calculation(tmp_path / "calc", spin=0)
    output = path / "cell.out"
    output.write_text(output.read_text() + "scf.EigenvalueSolver Band\nBand.dispersion off # on is not the value\n"
                      + "Band.Nkpath 1\n<Band.kpath\nEigenvalues (Hartree) of SCF KS-eq.\n"
                      + "kloop= 1\nk1= 0 k2= 0 k3= 0\n\n1 2.0 2.0\n\n")
    assert parser_for(path).get_eigenvalue(0)[_keys.ENERGY_EIGENVALUE_KEY].shape == (1, 1, 1)
