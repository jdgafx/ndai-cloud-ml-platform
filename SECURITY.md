# Security policy

Do not place API keys, access tokens, service-account files, private keys, personal information, customer content, or proprietary datasets in this repository or its issue tracker.

Supply credentials at runtime via a secret manager, workload identity, Application Default Credentials, or environment variables managed outside the repository. Rotate any credential that may have been committed. Report suspected exposure privately to the repository owner.

The sample index stores caller-supplied records locally; protect the database file according to the sensitivity and retention requirements of its source data.
