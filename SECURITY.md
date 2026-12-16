# Security and intended use

Run the demo on loopback with its fictional catalog. The service performs read-only evidence
lookup and cites the exact active source revision. The interface treats the question and
returned text as data. Validation errors omit submitted values.

An organizational deployment would need source authorization, revision governance and
separate validation for its intended workflows. A related record indicates a search match
for manual review. The current test suite demonstrates citation integrity and documents
where the evidence gate accepts an ambiguous question.

The reviewed lookup verifies each approved quote against its active source revision at
startup and sends questions to review when their matches are weak. The benchmark records an
unsupported request that still matched a procedural quote. The batch status describes the
lookup decision. See the [quote-level evaluation](docs/reviewed-answers.md).

Report issues privately with the affected commit and a synthetic example.
