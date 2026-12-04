Unlabeled Dataset

Overview

The Unlabeled dataset was constructed based on compound data registered in PubChem, a public database of chemical compounds, and the data for α-, β-, and γ-cyclodextrins (CyDs).


Data Source

The CID-SMILES.gz file obtained from the PubChem FTP site was used to retrieve candidate guest molecules [22].

URL: https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz

Date accessed: June 18, 2026


From this file, Compound IDs (CIDs) and SMILES strings were extracted. CIDs were used as compound identifiers.

The SMILES strings were standardized and canonicalized using RDKit. The resulting structural information was used to generate molecular descriptors and fingerprints, as described below.

In addition, SMILES strings with neutralized charges and removed stereochemical information were prepared based on the standardized and canonicalized SMILES. These SMILES strings were used to identify identical guest molecules.


Guest Molecule Selection

Candidate guest molecules were selected according to the following criteria:

1.Consisting of a single molecular structure.

2.Containing only the following elements: hydrogen (H), carbon (C), nitrogen (N), oxygen (O), sulfur (S), phosphorus (P), fluorine (F), chlorine (Cl), bromine (Br), and iodine (I).

3.Having a molecular weight of 600 or less.

4.Not being included in the association constant dataset reported by Tahıl et al.

A total of 20,000 compounds were extracted from the compounds satisfying all of the above criteria. The resulting dataset containing these 20,000 compounds is stored in ./Processed/sampled_df.gz.


Data Usage and Redistribution

According to the Fair Use Disclaimer provided in the PubChem FTP site README, NCBI itself does not impose restrictions on the use or distribution of the data contained in its databases. However, original data submitters may claim patent, copyright, or other intellectual property rights over some or all of the data they have submitted. Therefore, NCBI cannot guarantee unrestricted permission for the use, copying, or distribution of such data.

Reference: https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/README


License of the Processed Dataset

The `sampled_df.gz` file is a sampled and processed dataset derived
from PubChem compound records.

This repository does not claim ownership of the underlying chemical
information or grant any additional rights to third-party content.
The use and redistribution of this dataset remain subject to the
applicable rights and terms described above.
