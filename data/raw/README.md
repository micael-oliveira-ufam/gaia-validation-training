# Raw screening outputs

Unmodified outputs of the screening runs on the Leishmania HTS library (about 195 thousand molecules),
as exported by the platform. The affinity tables used for training (`../qsar/afinidade_*.csv.gz`) are derived from
the docking files by `tools/preparar_afinidades.py`.

| Folder | Content |
|---|---|
| `docking_vina/5USF/` | AutoDock Vina energies, receptor 5USF, in six chunks (`.xlsx`, and one `.csv.gz`) |
| `docking_vina/2WUU/` | Vina energies, receptor 2WUU, four chunks (`.csv.gz`) |
| `docking_vina/9N67/` | Vina energies, receptor 9N67, all molecules (`.csv.gz`) |
| `docking_vina/4JZX/` | Vina energies, receptor 4JZX (`.csv.gz`) |
| `admet/` | ADMET-AI predictions for about 196 thousand molecules (`.csv.gz`) |

Notes
- The CSV files were compressed with gzip without changing their content (the `.xlsx` files are as exported).
- Each CSV starts with its column header line and a `# triagem ...` line recording the run (mode, protein, box, GPU).
- Rows with `estado = erro` (for example an invalid SMILES) are kept; the training scripts keep only valid
  (negative) affinities.
- The chunks differ in format and in columns because they were exported by different versions of the platform.
