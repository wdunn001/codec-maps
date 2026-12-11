# Commercial Licensing

codec-maps is published under the [GNU Affero General Public License v3.0
or later](LICENSE) (AGPLv3) by Quasarke LLC. AGPLv3 is a free, OSI-approved
open source license with a copyleft and network-use clause: anyone who
runs a modified version of the Licensed Work as a network service must
offer the source of their modified version to the users of that service.

## Important: scope of this license

AGPLv3 covers **only** the conversion scripts, schema documentation,
and index files in this repository. It does **not** cover the contents of
the `maps/` directory.

Tokenizer maps in `maps/` are derived from each upstream model's tokenizer
files and inherit the license of the source model (e.g., Llama Community
License, Apache-2.0, Qwen Research License, OpenAI usage terms, etc.). If
you redistribute or commercially exploit an individual map, that map's
upstream license governs. This License does not. Quasarke LLC has
no power to relicense upstream vendor data, and this License does not
attempt to.

## When you do NOT need a commercial license (for the Licensed Work)

AGPLv3 is free for everyone, with no revenue threshold and no production
carve-out. You may use, copy, modify, and redistribute the Licensed Work
(i.e., the non-`maps/` parts of this repository) at no cost, including in
production and as a network service, as long as your use complies with
AGPLv3, most notably: you are willing to release the source of any
modified version you run as a service.

## When you DO need a commercial license (for the Licensed Work)

You need a commercial license from Quasarke LLC if AGPLv3's terms do not
work for your organization, typically because you want to run a modified
version of the Licensed Work as a network service, or embed it in a
product, without releasing your modifications under AGPLv3.

A commercial license removes the AGPLv3 copyleft and network-use
obligations and provides:

- Production use rights without AGPLv3's share-alike requirement.
- Written terms suitable for enterprise procurement and legal review.
- Optional add-ons (support, indemnification, etc.) on request.

A commercial license from Quasarke LLC does **not** grant you any
additional rights in the `maps/` data; that data is governed by upstream
vendor licenses. You must comply with those separately.

## Pricing

Pricing is on request and depends on use case, scale, and which add-ons
you need. There is no published price list. We aim to be reasonable.

## Contact

To request a commercial license, ask about pricing, or discuss anything
license-related, email:

**licensing@quasarke.com**

Please include:

- Your organization's legal name.
- A short description of how you intend to use codec-maps.
- Approximate scale (e.g., requests per day, number of deployments).
- Any add-ons you're interested in (support, indemnification, etc.).

We typically respond within a few business days.

## Notes

- Commits made before this relicense remain available under their original
  license (MIT or BUSL-1.1, depending on when they were published) for
  anyone who already has them. The relicense to AGPLv3 applies to all
  future commits and releases of the Licensed Work.
- The AGPLv3 change is restricted to the non-`maps/` portions of this
  repository. The `maps/` directory's licensing is unchanged by this
  relicense.
