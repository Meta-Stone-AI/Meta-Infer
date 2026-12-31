## Change and motivation

<!-- Explain the problem and link the issue. Name affected profiles, roles and hardware. -->

## Compatibility

<!-- Note changed environment keys, operators, file paths and defaults.
Describe migration and native fallback behavior. For new upstream code, record provenance and license. -->

## Validation

<!-- Give commands and results. Distinguish passed, failed and skipped checks. -->
- CPU checks and documentation
- Source replay, image and GPU checks when applicable
- For measured changes, baseline, hardware, workload, warmup and output quality

## Review checklist

- [ ] I updated relevant tests and documentation, including the migration guide for renamed interfaces.
- [ ] I checked affected upstream hashes and build inputs, or left both unchanged.
- [ ] I removed credentials, private addresses, model data and sensitive logs.
