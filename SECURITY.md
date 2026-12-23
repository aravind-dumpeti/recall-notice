# Security

Recall Notice stores documents and a record of who asked what, so both need protecting. This page says what the software does, what it does not do, and what the person running it has to do.

**Status:** reviewed and attacked by its author with an AI assistant in December 2026. No independent penetration test has been done. Get one before using it with sensitive data at a company.

## Report a problem

Use **Report a vulnerability** under the Security tab of this repository. Please don't open a public issue.

## What the December 2026 review found

| Problem in version 0.2 | Fixed in 0.3 by |
|---|---|
| No accounts. Anyone who could reach the server could read and change everything. | Accounts with three roles. Without accounts, only the same computer can connect. |
| A website open in the same browser could read stored answers by pointing its own name at your computer (DNS rebinding). | Requests must use a local address until accounts exist. |
| Another website could trigger actions such as sending approved messages. | Cross-site requests are refused, and the session cookie is SameSite=Strict. |
| A 500 KB Word file could hang the server for over a minute. | Unpacked size is checked first. PDF and Word files are read in a separate process with a time limit and, on Linux, a memory limit. |
| Very large requests could tie up the server. | Size limits on every request, and rate limits on asking, uploading and signing in. |
| Anyone could ask or approve under someone else's name. | The signed-in name is always the one recorded. |
| Other accounts on the same computer could read the database file. | Only its owner can open the file. |
| No way to delete one person's data. | Erase by person or by age. The text is overwritten in the database file. |

Every row has a test in [tests/test_security.py](tests/test_security.py).

## How it works

- **Passwords** are stored as salted scrypt hashes. The minimum is 12 characters. Five wrong tries lock that name out from that address for 15 minutes.
- **Sessions** end after 2 hours without use, or 12 hours at most. Only a hash of the session key is stored. Changing a password ends that person's other sessions.
- **HTTPS** is required to sign in from another computer.
- **The page** runs only its own script, allowed by hash. Text from documents and people is escaped.
- **The activity log** records sign-ins, publishing, approvals, downloads, erasing and account changes, without the text of any question.
- **Language models** never see API keys or other people's questions. Any sentence without a valid citation is dropped, which limits what instructions hidden in a document can achieve. It does not make prompt injection impossible.

## What it does not do

- **No encryption of the database file.** Turn on disk encryption (FileVault, BitLocker or LUKS) and encrypt backups.
- **No permissions per document.** Everyone who can ask can get an answer from any document. Do not add a document that some of your users must not see.
- **No single sign-on or two-factor sign-in.**
- **Admins can change the log.** It is a record, not proof against someone who controls the server.
- **Erasing does not reach backups**, downloaded files, messages already sent or an online AI model's own records.
- **No compliance certificate.** Nothing here has been checked against ISO 27001, SOC 2, the Australian Privacy Act or the GDPR.

## Before you use it with real data

1. Create accounts and give each person the lowest role that works.
2. Put it behind HTTPS and set `RECALL_NOTICE_HOSTS`.
3. Keep `RECALL_NOTICE_OPEN` unset. It is for the public demo only, and the Docker image turns it on.
4. Turn on disk encryption and make encrypted backups.
5. Decide how long to keep answers, and schedule `recall-notice erase --older-than`.
6. Tell people that their questions are stored.
7. Use the default quoted answers or a local model if documents must not leave your network.
8. Install updates, and have someone independent test it.
