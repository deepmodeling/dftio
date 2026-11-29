import os
import h5py
import numpy as np
import pytest
import shutil
from scipy.linalg import block_diag
from scipy.sparse import csr_matrix
from dftio.constants import ABACUS2DFTIO
from dftio.io.abacus.abacus_parser import AbacusParser
from dftio.data import _keys

@pytest.fixture
def abacus_parser(tmp_path):
    """Fixture for AbacusParser that creates a temporary directory structure."""
    # The parser expects a directory structure like:
    # root/
    #   prefix_001/
    #     OUT.ABACUS/
    #       ...
    #   prefix_002/
    #     OUT.ABACUS/
    #       ...
    
    # Create a temporary directory structure that the parser expects
    calc_dir = tmp_path / "calculation"
    calc_dir.mkdir()
    out_abacus_dir = calc_dir / "OUT.ABACUS"
    out_abacus_dir.mkdir()

    # Copy the test data to the temporary directory
    test_data_src = "test/data/abacus_scf/OUT.ABACUS"
    for item in os.listdir(test_data_src):
        s = os.path.join(test_data_src, item)
        d = os.path.join(out_abacus_dir, item)
        if os.path.isdir(s):
            shutil.copytree(s, d, symlinks=False, ignore=None)
        else:
            shutil.copy2(s, d)

    # Create a dummy kpoints file
    with open(out_abacus_dir / "kpoints", "w") as f:
        f.write("nkstot now = 2\n")
        f.write("KPOINTS \n")
        f.write("0.0 0.0 0.0 1.0\n")
        f.write("0.5 0.5 0.5 1.0\n")

    return AbacusParser(
        root=str(tmp_path),
        prefix='calculation'
    )


@pytest.fixture
def abacus_gets_parser():
    """Parser backed by a real ABACUS get_S calculation."""
    return AbacusParser(
        root="test/data",
        prefix="abacus_gets",
    )

def test_abacus_parser_init(abacus_parser, tmp_path):
    """Test AbacusParser initialization."""
    assert abacus_parser.root == str(tmp_path)
    assert abacus_parser.prefix == 'calculation'
    assert len(abacus_parser.raw_datas) == 1
    assert abacus_parser.raw_datas[0] == str(tmp_path / "calculation")

def test_get_structure(abacus_parser):
    """Test parsing of structure files."""
    structure = abacus_parser.get_structure(0)
    assert structure is not None
    assert _keys.ATOMIC_NUMBERS_KEY in structure
    assert _keys.POSITIONS_KEY in structure
    assert _keys.CELL_KEY in structure
    assert _keys.PBC_KEY in structure
    assert len(structure[_keys.ATOMIC_NUMBERS_KEY]) == 1
    assert structure[_keys.ATOMIC_NUMBERS_KEY][0] == 13
    assert structure[_keys.POSITIONS_KEY].shape == (1, 1, 3)
    assert structure[_keys.CELL_KEY].shape == (1, 3, 3)

def test_get_eigenvalue(abacus_parser):
    """Test parsing of eigenvalues."""
    eigenvalues = abacus_parser.get_eigenvalue(0)
    assert eigenvalues is not None
    assert _keys.ENERGY_EIGENVALUE_KEY in eigenvalues
    assert _keys.KPOINT_KEY in eigenvalues
    assert eigenvalues[_keys.ENERGY_EIGENVALUE_KEY].shape == (1, 47, 16)
    assert eigenvalues[_keys.KPOINT_KEY].shape == (2, 3)

def test_get_basis(abacus_parser):
    """Test parsing of basis set."""
    basis = abacus_parser.get_basis(0)
    assert basis is not None
    assert isinstance(basis, dict)
    assert "Al" in basis

def test_get_blocks(abacus_parser):
    """Test parsing of blocks (Hamiltonian/Overlap)."""
    # This test requires the sparse matrix files to be present.
    # The fixture copies 'test/data/abacus/OUT.ABACUS' which contains 'data-HR-sparse_SPIN0.csr' etc.
    
    # We need to check if the parser can read them.
    # Note: get_blocks reads 'running_scf.log' (or similar) to get orbital info first.
    # The fixture copies 'running_scf.log' as well.
    
    # However, the fixture creates a dummy kpoints file but copies other files.
    # We need to make sure 'running_scf.log' is consistent with the sparse matrices if the parser checks dimensions.
    # The parser reads 'Matrix Dimension of ...' from the csr file.
    
    # Let's try to run it.
    ham, ovp, dm = abacus_parser.get_blocks(0, hamiltonian=True, overlap=True, density_matrix=False)
    
    assert ham is not None
    assert isinstance(ham, list)
    assert len(ham) > 0
    assert isinstance(ham[0], dict)
    
    assert ovp is not None
    assert isinstance(ovp, list)
    assert len(ovp) > 0
    assert isinstance(ovp[0], dict)


def test_parse_matrix_only_densifies_nonzero_atom_blocks(
    abacus_parser, tmp_path, monkeypatch
):
    source = np.zeros((5, 5), dtype=np.float64)
    source[0:2, 0:2] = [[1.0, 2.0], [3.0, 4.0]]
    source[0:2, 3:5] = [[5.0, 0.0], [0.0, 6.0]]
    source[2, 2] = 1e-12  # Stored in CSR, but below the parser's block cutoff.
    source[3:5, 2:3] = [[7.0], [8.0]]
    sparse = csr_matrix(source)
    matrix_path = tmp_path / "matrix.csr"
    matrix_path.write_text(
        "Matrix Dimension of S(R): 5\n"
        "Matrix number of S(R): 1\n"
        f"0 0 0 {sparse.nnz}\n"
        + " ".join(map(str, sparse.data)) + "\n"
        + " ".join(map(str, sparse.indices)) + "\n"
        + " ".join(map(str, sparse.indptr)) + "\n"
    )

    converted_shapes = []
    original_toarray = csr_matrix.toarray

    def tracked_toarray(matrix, *args, **kwargs):
        converted_shapes.append(matrix.shape)
        return original_toarray(matrix, *args, **kwargs)

    monkeypatch.setattr(csr_matrix, "toarray", tracked_toarray)
    blocks, norbits = abacus_parser.parse_matrix(
        str(matrix_path),
        nsites=3,
        site_norbits=np.array([2, 1, 2]),
        orbital_types_dict={1: [0, 0], 2: [0], 3: [0, 0]},
        element=np.array([1, 2, 3]),
        factor=2.0,
    )

    assert norbits == 5
    assert set(blocks) == {"0_0_0_0_0", "0_2_0_0_0", "2_1_0_0_0"}
    np.testing.assert_array_equal(blocks["0_0_0_0_0"], source[0:2, 0:2] * 2.0)
    np.testing.assert_array_equal(blocks["0_2_0_0_0"], source[0:2, 3:5] * 2.0)
    np.testing.assert_array_equal(blocks["2_1_0_0_0"], source[3:5, 2:3] * 2.0)
    assert converted_shapes
    assert (5, 5) not in converted_shapes
    assert all(rows <= 2 and cols <= 2 for rows, cols in converted_shapes)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64])
def test_abacus_basis_transform_matches_dense_multiplication(abacus_parser, dtype):
    l_lefts = [0, 1, 2]
    l_rights = [2, 0, 1]
    left = block_diag(*(ABACUS2DFTIO[l_value] for l_value in l_lefts))
    right = block_diag(*(ABACUS2DFTIO[l_value] for l_value in l_rights))
    source = np.arange(left.shape[0] * right.shape[0], dtype=np.float32).reshape(
        left.shape[0], right.shape[0]
    ).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        source += source * 0.5j

    expected = left @ source @ right.T
    actual = abacus_parser.transform(source, l_lefts, l_rights)

    assert actual.dtype == source.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("step", [0, 1])
def test_descriptive_csr_selects_one_ionic_record(abacus_parser, tmp_path, step):
    matrix_path = tmp_path / "matrix.csr"
    matrix_path.write_text("".join(
        f" --- Ionic Step {index+1} ---\n# print H matrix in real space H(R)\n"
        "1 # number of localized basis\n1 # number of Bravais lattice vector R\n"
        f"# CSR Format\n0 0 0 1\n# CSR values\n{value}\n"
        "# CSR column indices\n0\n# CSR row pointers\n0 1\n\n"
        for index, value in enumerate([2.0, 7.0])
    ))
    blocks, dimension = abacus_parser.parse_matrix(
        str(matrix_path), 1, np.array([1]), {1: [0]}, np.array([1]), 1, step=step,
    )
    assert dimension == 1
    np.testing.assert_array_equal(blocks["0_0_0_0_0"], [[2.0 if step == 0 else 7.0]])
    with pytest.raises(ValueError, match="step 2"):
        abacus_parser.parse_matrix(str(matrix_path), 1, np.array([1]), {1: [0]},
                                   np.array([1]), 1, step=2)


@pytest.mark.parametrize("contents", ["", "# truncated header\n", "Matrix Dimension of S(R): 1\nMatrix number of S(R): 1\n", "Matrix Dimension of S(R): 1\nMatrix number of S(R): 1\n\n# no blocks\n"])
def test_missing_csr_record_is_rejected(abacus_parser, tmp_path, contents):
    matrix_path = tmp_path / "matrix.csr"
    matrix_path.write_text(contents)
    with pytest.raises(ValueError, match="matrix record"):
        abacus_parser.parse_matrix(str(matrix_path), 1, np.array([1]), {1: [0]}, np.array([1]), 1)


def test_zero_nnz_csr_record_is_valid(abacus_parser, tmp_path):
    matrix_path = tmp_path / "matrix.csr"
    matrix_path.write_text("Matrix Dimension of S(R): 1\nMatrix number of S(R): 1\n0 0 0 0\n")
    assert abacus_parser.parse_matrix(str(matrix_path), 1, np.array([1]), {1: [0]},
                                      np.array([1]), 1) == ({}, 1)


@pytest.mark.parametrize("get_s", [False, True])
def test_overlap_accepts_sr_nao_filename(abacus_parser, abacus_gets_parser, tmp_path, get_s):
    parser = abacus_gets_parser if get_s else abacus_parser
    source = parser.raw_datas[0]
    calculation = tmp_path / "renamed"
    shutil.copytree(source, calculation)
    output = calculation / "OUT.ABACUS"
    legacy = output / ("SR.csr" if get_s else "data-SR-sparse_SPIN0.csr")
    legacy.rename(output / "sr_nao.csr")
    renamed = AbacusParser(root=[str(calculation)], prefix="")
    assert renamed.get_blocks(0, hamiltonian=False, overlap=True)[1][0]


def test_abacus_gets_structure_and_basis(abacus_gets_parser):
    assert abacus_gets_parser.get_mode(0) == "get_S"

    structure = abacus_gets_parser.get_structure(0)
    assert structure[_keys.ATOMIC_NUMBERS_KEY].tolist() == [13]
    assert structure[_keys.POSITIONS_KEY].shape == (1, 1, 3)
    assert structure[_keys.CELL_KEY].shape == (1, 3, 3)
    assert abacus_gets_parser.get_basis(0) == {"Al": "4s4p1d"}


def test_abacus_gets_overlap_blocks(abacus_gets_parser):
    ham, ovp, dm = abacus_gets_parser.get_blocks(
        0,
        hamiltonian=False,
        overlap=True,
        density_matrix=False,
    )

    assert ham is None
    assert dm is None
    assert isinstance(ovp, list) and len(ovp) == 1

    blocks = ovp[0]
    assert len(blocks) == 13
    onsite = blocks["0_0_0_0_0"]
    assert onsite.shape == (21, 21)
    assert onsite.dtype == np.float32
    assert np.allclose(np.diag(onsite), 1.0)
    assert np.allclose(
        blocks["0_0_-1_0_0"],
        blocks["0_0_1_0_0"].T,
    )


@pytest.mark.parametrize(
    ("hamiltonian", "density_matrix", "requested"),
    [
        (True, False, "Hamiltonian"),
        (False, True, "density matrix"),
    ],
)
def test_abacus_gets_rejects_unavailable_matrices(
    abacus_gets_parser,
    hamiltonian,
    density_matrix,
    requested,
):
    with pytest.raises(ValueError, match=requested):
        abacus_gets_parser.get_blocks(
            0,
            hamiltonian=hamiltonian,
            overlap=True,
            density_matrix=density_matrix,
        )


def test_abacus_gets_writes_overlaps_h5(abacus_gets_parser, tmp_path):
    abacus_gets_parser.write(
        idx=0,
        outroot=tmp_path,
        format="dat",
        eigenvalue=False,
        hamiltonian=False,
        overlap=True,
        density_matrix=False,
        band_index_min=0,
    )

    output_dir = tmp_path / "Al.0"
    assert (output_dir / "basis.dat").exists()
    assert (output_dir / "info.json").exists()

    with h5py.File(output_dir / "overlaps.h5", "r") as overlap_file:
        assert list(overlap_file.keys()) == ["0"]
        assert len(overlap_file["0"]) == 13
        onsite = overlap_file["0"]["0_0_0_0_0"][:]
        assert onsite.shape == (21, 21)
        assert np.allclose(np.diag(onsite), 1.0)
