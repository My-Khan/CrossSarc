# Getting a Zenodo DOI for this repository

1. **Create the GitHub repository** (public), e.g. `CrossSarc`, and push this folder:
   ```bash
   cd CrossSarc
   git init && git add . && git commit -m "CrossSarc v1.0.0"
   git branch -M main
   git remote add origin https://github.com/<your-username>/CrossSarc.git
   git push -u origin main
   ```
2. **Link Zenodo to GitHub.** Sign in at https://zenodo.org with your GitHub account (or link it under *Account → Linked accounts*). Then open *Account → GitHub*, find `CrossSarc` and switch it **On**. Zenodo reads `.zenodo.json` for the record metadata.
3. **Make a release on GitHub.** *Releases → Draft a new release*, tag `v1.0.0`, title `CrossSarc v1.0.0`, publish. Zenodo archives the release within a few minutes and assigns a DOI.
4. **Add the DOI back.** Copy the DOI from the Zenodo record and replace `XXXXXXX` in `README.md` (badge) and `CITATION.cff`, then commit. Cite the DOI in the paper's Data/Code Availability statement.

Notes
* Zenodo gives two DOIs: a *concept* DOI (always points to the latest version) and a *version* DOI. Cite the concept DOI in the paper unless the journal asks for a specific version.
* A Zenodo record cannot be deleted once published. Check the README, authors and files before step 3.
* Add co-authors and ORCID iDs to `.zenodo.json` and `CITATION.cff` before the first release.
