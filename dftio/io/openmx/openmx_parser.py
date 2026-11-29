import os
import numpy as np
import re
import glob
import warnings
from dftio.io.parse import Parser, ParserRegister
from dftio.data import _keys
import ase.data
from collections import Counter
from dftio.constants import orbitalId, OPENMX2DFTIO, Bohr2Ang, Harte2eV
import dpdata
from ase.io import read
from scipy.linalg import block_diag

@ParserRegister.register("openmx")
class OpenmxParser(Parser):
    def __init__(
            self,
            root,
            prefix,
            **kwargs
            ):
        super(OpenmxParser, self).__init__(root, prefix, **kwargs)
        self._cache_idx = -1
        self._cache_data = None

        def load_system(idx):
            mode = self.get_mode(idx)
            if mode == 'Nomd':
                cif_files = glob.glob(os.path.join(self.raw_datas[idx], "*.cif"))
                if not cif_files:
                    raise FileNotFoundError("OpenMX CIF file not found")
                return dpdata.System(
                    self._read_cif_without_spacegroup_warning(cif_files[0]),
                    fmt="ase/structure",
                )
            return dpdata.LabeledSystem(
                os.path.join(self.raw_datas[idx], "openmx"),
                fmt='openmx/md',
            )

        self.raw_sys = self._load_valid_inputs(load_system)

    def _read_cif_without_spacegroup_warning(self, path):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"crystal system '.*' is not interpreted for space group .*",
                category=UserWarning,
            )
            return read(path)

    def _output_lines(self, idx):
        paths = sorted(glob.glob(os.path.join(self.raw_datas[idx], "*.out")))
        if not paths:
            raise FileNotFoundError("OpenMX .out file not found")
        with open(paths[0]) as stream:
            return stream.readlines()

    @staticmethod
    def _settings(lines):
        """Read echoed input keywords without depending on their order."""
        settings = {}
        for line in lines:
            parts = re.split(r"[#!]", line, maxsplit=1)[0].split()
            if parts:
                settings[parts[0].lower()] = parts[1:]
        return settings

    def get_mode(self, idx):
        values = self._settings(self._output_lines(idx)).get("md.type", ["nomd"])
        return "Nomd" if values[0].lower() == "nomd" else "md"

    def get_structure(self, idx):
        data = self._read_scfout_file(idx, read_matrices=False)
        return {
            _keys.ATOMIC_NUMBERS_KEY: np.asarray(data["element_list"], dtype=np.int32),
            _keys.PBC_KEY: np.array([True, True, True]),
            _keys.POSITIONS_KEY: (data["Gxyz"] * Bohr2Ang)[None].astype(self.real_dtype),
            _keys.CELL_KEY: (data["tv"] * Bohr2Ang)[None].astype(self.real_dtype),
        }

    def _eigenvalue_result(self, eigenvalues, kpoints, band_index_min):
        """Keep frames and spin separate; unpolarized output retains its 3D layout."""
        values = np.asarray(eigenvalues, dtype=np.float64)  # kpoint, spin, band
        if values.ndim != 3 or not values.size:
            raise ValueError("No complete OpenMX eigenvalue table found")
        values = np.moveaxis(values, 1, 0)[:, :, band_index_min:] * Harte2eV
        if values.shape[0] > 1:
            values = values[None]  # frame, spin, kpoint, band
        return {
            _keys.ENERGY_EIGENVALUE_KEY: values.astype(self.real_dtype),
            _keys.KPOINT_KEY: np.asarray(kpoints, dtype=self.real_dtype),
        }

    @staticmethod
    def _eigenvalue_rows(lines, nspin):
        rows = []
        for line in lines:
            parts = line.split()
            if parts and parts[0].isdigit():
                if int(parts[0]) != len(rows) + 1:
                    raise ValueError("Nonsequential OpenMX eigenvalue indices")
                try:
                    values = [float(value.replace("D", "E")) for value in parts[1:]]
                except ValueError as error:
                    raise ValueError("Invalid OpenMX eigenvalue row") from error
                if len(values) < nspin:
                    raise ValueError("Incomplete OpenMX spin eigenvalue row")
                rows.append(values[:nspin])
            elif rows:
                break
        if not rows:
            raise ValueError("No OpenMX eigenvalue rows found")
        return np.asarray(rows).T

    def get_eigenvalue(self, idx, band_index_min=0):
        if self.get_mode(idx) != "Nomd":
            raise NotImplementedError("OpenMX trajectory eigenvalues are not supported")
        lines = self._output_lines(idx)
        settings = self._settings(lines)
        solver = settings.get("scf.eigenvaluesolver", [""])[0].lower()
        dispersion = settings.get("band.dispersion", ["off"])[0].lower()
        if solver == "band" and dispersion == "on":
            if "band.nkpath" not in settings or "<band.kpath" not in settings:
                raise ValueError("OpenMX band dispersion requires Band.Nkpath and Band.kpath")
            paths = sorted(glob.glob(os.path.join(self.raw_datas[idx], "*.Band")))
            if not paths:
                raise FileNotFoundError("OpenMX .Band file not found")
            return self._read_band_file(paths[0], int(settings["band.nkpath"][0]), band_index_min)

        heading = re.compile(r"Eigenvalues \(Hartree\) (of|for) SCF KS-eq\.", re.I)
        sections = [(i, heading.search(line)) for i, line in enumerate(lines) if heading.search(line)]
        if not sections:
            # Cluster calculations can write the spectrum to the companion .EV file.
            for ev_path in sorted(glob.glob(os.path.join(self.raw_datas[idx], "*.EV"))):
                with open(ev_path) as stream:
                    lines = stream.readlines()
                sections = [(i, heading.search(line)) for i, line in enumerate(lines) if heading.search(line)]
                if sections:
                    break
        if not sections:
            raise ValueError("Cannot find OpenMX SCF eigenvalue section")
        section, match = sections[-1]
        nspin = 2 if settings.get("scf.spinpolarization", ["off"])[0].lower() == "on" else 1
        if match.group(1).lower() == "for":
            values = [self._eigenvalue_rows(lines[section+1:], nspin)]
            return self._eigenvalue_result(values, [[0., 0., 0.]], band_index_min)

        starts = [i for i in range(section+1, len(lines)) if "kloop" in lines[i].lower()]
        if not starts:
            raise ValueError("Cannot find kloop before end of OpenMX eigenvalue section")
        kpoints, values = [], []
        for start, end in zip(starts, starts[1:] + [len(lines)]):
            block = lines[start+1:end]
            coordinates = next((i for i, line in enumerate(block) if "k1" in line), None)
            if coordinates is None:
                raise ValueError("Missing OpenMX k-point coordinates")
            found = re.findall(r"k[123]\s*=\s*([-+0-9.eEdD]+)", block[coordinates])
            if len(found) != 3:
                raise ValueError("Incomplete OpenMX k-point coordinates")
            kpoints.append([float(value.replace("D", "E")) for value in found])
            values.append(self._eigenvalue_rows(block[coordinates+1:], nspin))
        return self._eigenvalue_result(values, kpoints, band_index_min)

    def _read_band_file(self, band_path, nkpath, band_index_min=0):
        """
        Read eigenvalues and k-points from openmx.Band file.
        """
        with open(band_path, 'r') as f:
            line = f.readline().split()
            nbands = int(line[0])
            spin_pol = int(line[1]) # 0: non-spin, 1: spin
            f.readline()
            line = f.readline().strip()
            assert int(line) == nkpath
            for _ in range(nkpath):
                f.readline()
            kpts = []
            eigenvalues = [] # [kpt][spin][band]

            if spin_pol == 0:
                while True:
                    line = f.readline()
                    if not line or not line.strip():
                        break
                    parts = line.split()
                    assert len(parts) == 4 and parts[0] == str(nbands)
                    kpts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    line = f.readline()
                    parts = line.split()
                    assert len(parts) == nbands
                    eigenvalues.append([[float(x) for x in parts]])
            else:
                while True:
                    line = f.readline()
                    if not line or not line.strip():
                        break
                    eigs_up = []
                    eigs_down = []
                    parts1 = line.split()
                    assert len(parts1) == 4 and parts1[0] == str(nbands)
                    kpts.append([float(parts1[1]), float(parts1[2]), float(parts1[3])])
                    line = f.readline()
                    parts = line.split()
                    assert len(parts) == nbands
                    eigs_up.extend([float(x) for x in parts])

                    line = f.readline()
                    parts2 = line.split()
                    assert parts2 == parts1
                    line = f.readline()
                    parts = line.split()
                    assert len(parts) == nbands
                    eigs_down.extend([float(x) for x in parts])
                    eigenvalues.append([eigs_up, eigs_down])

        return self._eigenvalue_result(eigenvalues, kpts, band_index_min)


    def get_basis(self, idx):
        data = self._read_scfout_file(idx, read_matrices=False)
        orbital_types = data["orbital_types"]
        element_list = data["element_list"]

        basis = {}
        for i, elem_num in enumerate(element_list):
            elem_sym = ase.data.chemical_symbols[elem_num]
            if elem_sym not in basis:
                orbs = orbital_types[i]
                counts = Counter(orbs)
                basis_str = ""
                for l in sorted(counts.keys()):
                    basis_str += f"{counts[l]}{orbitalId[l]}"
                basis[elem_sym] = basis_str
        return basis

    def get_blocks(self, idx, hamiltonian=True, overlap=False, density_matrix=False):
        if self.get_mode(idx) != "Nomd":
            raise NotImplementedError("OpenMX trajectory matrices are not supported")
        data = self._read_scfout_file(idx, read_matrices=True)
        hamiltonians = self._build_general_matrix(data, "hamiltonian") if hamiltonian else {}
        for key in hamiltonians:
            hamiltonians[key] *= Harte2eV
        overlaps = self._build_general_matrix(data, "overlap") if overlap else {}
        densities = self._build_general_matrix(data, "density_matrix") if density_matrix else {}
        return [hamiltonians], [overlaps], [densities]

    def _build_general_matrix(self, data, matrix_type):
        spin = data["SpinP_switch"]
        if spin not in (0, 1, 3):
            raise ValueError(f"Unsupported OpenMX spin flag: {spin}")
        if matrix_type == "hamiltonian":
            real, imag = data["Hk"], data["iHk"]
        elif matrix_type == "density_matrix":
            real, imag = data["DM"], data["iDM"]
        elif matrix_type == "overlap":
            real, imag = [data["OLP"]], None
        else:
            raise ValueError(f"Unknown matrix type: {matrix_type}")

        matrices, orbital_pairs = {}, {}
        orbitals = data["orbital_types"]
        for i in range(data["atomnum"]):
            for neighbor in range(data["FNAN"][i]):
                j = int(data["natn"][i][neighbor])
                translation = data["atv_ijk"][data["ncn"][i][neighbor]]
                key = f"{i}_{j}_{translation[0]}_{translation[1]}_{translation[2]}"
                if matrix_type == "overlap" or spin == 0:
                    matrices[key] = self.transform(real[0][i][neighbor], orbitals[i], orbitals[j]).astype(self.real_dtype)
                elif spin == 1:
                    block = block_diag(real[0][i][neighbor], real[1][i][neighbor])
                    matrices[key] = self.transform(block, orbitals[i]*2, orbitals[j]*2).astype(self.real_dtype)
                else:
                    inverse = f"{j}_{i}_{-translation[0]}_{-translation[1]}_{-translation[2]}"
                    ni, nj = int(data["Total_NumOrbs"][i]), int(data["Total_NumOrbs"][j])
                    if key not in matrices:
                        matrices[key] = np.zeros((2*ni, 2*nj), dtype=np.complex128)
                    if inverse not in matrices:
                        matrices[inverse] = np.zeros((2*nj, 2*ni), dtype=np.complex128)
                    orbital_pairs[key], orbital_pairs[inverse] = (i, j), (j, i)
                    matrices[key][:ni, :nj] = real[0][i][neighbor] + 1j*imag[0][i][neighbor]
                    matrices[key][ni:, nj:] = real[1][i][neighbor] + 1j*imag[1][i][neighbor]
                    mixing_imag = real[3][i][neighbor]
                    if matrix_type == "hamiltonian":
                        mixing_imag = mixing_imag + imag[2][i][neighbor]
                    mixing = real[2][i][neighbor] + 1j*mixing_imag
                    matrices[key][:ni, nj:] = mixing
                    matrices[inverse][nj:, :ni] = mixing.conj().T
        # Raw reciprocal blocks must all be assembled before changing the basis.
        for key, (i, j) in orbital_pairs.items():
            matrices[key] = self.transform(matrices[key], orbitals[i]*2, orbitals[j]*2)
        return matrices

    def transform(self, mat, l_lefts, l_rights):
        if max(*l_lefts, *l_rights) > 3:
            # OPENMX2DFTIO supports up to f (3)
             raise NotImplementedError("Only support l = s, p, d, f.")
            
        block_lefts = block_diag(*[OPENMX2DFTIO[l_left] for l_left in l_lefts])
        block_rights = block_diag(*[OPENMX2DFTIO[l_right] for l_right in l_rights])

        return block_lefts @ mat @ block_rights.T


    @staticmethod
    def _multiread(stream, dtype, count):
        values = np.fromfile(stream, dtype=dtype, count=int(count))
        if values.size != count:
            raise ValueError("Truncated OpenMX SCFOUT file")
        return values

    @classmethod
    def _read_mixed_matrix(cls, stream, dtype, dims):
        return [cls._multiread(stream, dtype, count) for count in dims]

    @classmethod
    def _read_matrix_in_mixed_matrix(cls, stream, dtype, spins, atomnum, FNAN, natn, Total_NumOrbs):
        return [[[cls._multiread(stream, dtype, int(Total_NumOrbs[i])*int(Total_NumOrbs[j])).reshape(
                    int(Total_NumOrbs[i]), int(Total_NumOrbs[j]))
                  for j in natn[i]] for i in range(atomnum)] for _ in range(spins)]

    @classmethod
    def _read_3d_vecs(cls, stream, dtype, num):
        return cls._multiread(stream, dtype, 4*num).reshape(num, 4)[:, 1:4]

    @staticmethod
    def _orbital_shells(specification):
        shells = specification.lower()
        matches = list(re.finditer(r"([spdfgh])(\d+)(?:>(\d+))?", shells))
        if not matches or "".join(match.group(0) for match in matches) != shells:
            raise ValueError(f"Invalid OpenMX orbital specification: {specification}")
        types = []
        for match in matches:
            primitive = int(match.group(2))
            contracted = int(match.group(3) or primitive)
            if not 0 < contracted <= primitive:
                raise ValueError(f"Invalid OpenMX contraction: {match.group(0)}")
            types.extend(["spdfgh".index(match.group(1))]*contracted)
        return types

    def _read_species(self, idx, sizes):
        lines = self._output_lines(idx)
        definition = next((i for i, line in enumerate(lines)
                           if line.strip().lower() == "<definition.of.atomic.species"), None)
        if definition is None:
            raise ValueError("Missing OpenMX species definitions")
        species = {}
        for line in lines[definition+1:]:
            parts = re.split(r"[#!]", line, maxsplit=1)[0].split()
            if not parts:
                continue
            if parts[0].lower().startswith("definition.of.atomic.species>"):
                break
            if len(parts) < 3 or "-" not in parts[1]:
                break  # legacy echoed blocks may omit their closing marker
            basis_name, shells = parts[1].split("-", 1)
            element_match = re.match(r"([A-Z][a-z]?)", basis_name)
            element = element_match.group(1) if element_match else ""
            if element not in ase.data.atomic_numbers:
                raise ValueError(f"Cannot resolve OpenMX species {parts[0]} to an element")
            species[parts[0]] = (ase.data.atomic_numbers[element], self._orbital_shells(shells))
        coordinate_start = next((i for i, line in enumerate(lines)
                                 if "Fractional coordinates of the final structure" in line), None)
        if coordinate_start is None:
            raise ValueError("Missing OpenMX final structure labels")
        elements, orbitals, bases = [], [], {}
        for line in lines[coordinate_start+1:]:
            parts = line.split()
            if not parts or not parts[0].isdigit():
                if elements:
                    break
                continue
            if len(parts) < 2 or parts[1] not in species:
                raise ValueError("Unknown OpenMX site species")
            element, types = species[parts[1]]
            if element in bases and bases[element] != types:
                raise ValueError("OpenMX species with different bases for the same element are not supported")
            bases[element] = types
            elements.append(element)
            orbitals.append(types)
            if len(elements) == len(sizes):
                break
        if len(elements) != len(sizes):
            raise ValueError("OpenMX final structure atom count does not match SCFOUT")
        if any(sum(2*l+1 for l in types) != size for types, size in zip(orbitals, sizes)):
            raise ValueError("OpenMX orbital counts do not match SCFOUT")
        return elements, orbitals

    def _read_scfout_file(self, idx, read_matrices=False, one_frame_only=False):
        if self._cache_idx == idx and (not read_matrices or self._cache_data["Hk"] is not None):
            return self._cache_data
        paths = sorted(glob.glob(os.path.join(self.raw_datas[idx], "*.scfout")))
        if not paths:
            raise FileNotFoundError("OpenMX .scfout file not found")
        with open(paths[0], "rb") as stream:
            atomnum, encoded_spin, _, _, _, cell_count = self._multiread(stream, np.int32, 6)
            version, spin = divmod(int(encoded_spin), 4)
            if version != 3:
                raise ValueError(f"Unsupported OpenMX SCFOUT version {version}; only version 3 (OpenMX 3.9) is supported")
            if spin not in (0, 1, 3) or atomnum <= 0 or cell_count < 0:
                raise ValueError("Invalid OpenMX SCFOUT header")
            order_max = int(self._multiread(stream, np.int32, 1)[0])
            self._read_3d_vecs(stream, np.float64, cell_count+1)
            translations = self._read_3d_vecs(stream, np.int32, cell_count+1)
            sizes = self._multiread(stream, np.int32, atomnum)
            neighbors = self._multiread(stream, np.int32, atomnum)+1
            if np.any(sizes <= 0) or np.any(neighbors <= 0) or order_max < 0:
                raise ValueError("Invalid OpenMX SCFOUT dimensions")
            sites = [values-1 for values in self._read_mixed_matrix(stream, np.int32, neighbors)]
            cells = self._read_mixed_matrix(stream, np.int32, neighbors)
            if any(np.any((values < 0) | (values >= atomnum)) for values in sites):
                raise ValueError("Invalid OpenMX neighbor indices")
            if any(np.any((values < 0) | (values > cell_count)) for values in cells):
                raise ValueError("Invalid OpenMX translation indices")
            lattice = self._read_3d_vecs(stream, np.float64, 3)
            self._read_3d_vecs(stream, np.float64, 3)
            positions = self._read_3d_vecs(stream, np.float64, atomnum)
            data = dict(atomnum=atomnum, SpinP_switch=spin, atv_ijk=translations,
                        Total_NumOrbs=sizes, FNAN=neighbors, natn=sites, ncn=cells,
                        tv=lattice, Gxyz=positions, Hk=None, iHk=None, OLP=None, DM=None, iDM=None)
            if read_matrices:
                def read_components(count):
                    return self._read_matrix_in_mixed_matrix(stream, np.float64, count,
                                                            atomnum, neighbors, sites, sizes)

                data["Hk"] = read_components(spin+1)
                data["iHk"] = read_components(3) if spin == 3 else None
                data["OLP"] = read_components(1)[0]
                # Skip unused position/momentum overlaps without allocating their arrays.
                entries = sum(int(sizes[i])*sum(int(sizes[j]) for j in sites[i]) for i in range(atomnum))
                target = stream.tell() + 8*entries*(3*order_max+3)
                if target > os.fstat(stream.fileno()).st_size:
                    raise ValueError("Truncated OpenMX SCFOUT overlap components")
                stream.seek(target)
                data["DM"] = read_components(spin+1)
                data["iDM"] = read_components(2)
        data["element_list"], data["orbital_types"] = self._read_species(idx, sizes)
        self._cache_idx, self._cache_data = idx, data
        return data
