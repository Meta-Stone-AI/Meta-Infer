# Reporting a security issue

[English](SECURITY.md) · [简体中文](SECURITY.zh-CN.md)

## Contact maintainers privately

Use the repository host’s private vulnerability reporting feature if it is available. Otherwise, use an established private channel with the project maintainers.

If you cannot find a private channel, ask a maintainer how to reach the team privately. Keep technical details, affected deployments and attachments out of public issues, discussions, pull requests and CI logs.

## What to send

A short report should help maintainers identify the affected code and reproduce the issue in isolation.

- Include the source revision or image ID, the version from [VERSION](VERSION), the model profile, role and deployment mode where relevant.
- Describe the impact, required conditions, expected behavior and observed behavior.
- Provide the smallest safe reproducer you can, using synthetic inputs and redacted logs. Identify any workaround you have tested.

Omit credentials, private addresses, model weights, user prompts and production data. Check command lines, environment dumps, traces and image metadata before sharing them. If a credential may have been exposed, notify its owner through a trusted channel.

## Running a reproducer

Use an isolated environment you control. Review checkpoint code before enabling `--trust-remote-code`. Keep unreviewed changes away from deployment credentials, GPU workers with live traffic and privileged build infrastructure. Coordinate disclosure with maintainers through the private channel.
