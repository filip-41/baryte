// Sidebar examples backed by sample files in `playground/files/`.
// A `#` line becomes a note above the output of the command that follows it.

export const EXAMPLES = [
  {
    id: 'services',
    group: 'Start here',
    title: 'Validate YAML, fix losslessly, join with CSV',
    files: ['services.yaml', 'owners.csv', 'service.schema.json'],
    script: `# 1. Catch a schema bug in YAML with exact file:line:col and a snippet.
stury check --schema service.schema.json services.yaml

# 2. Fix it losslessly via CST edit: comments and layout stay untouched.
stury edit '.services[2].replicas = 4' services.yaml > fixed.yaml

# 3. Verify only one value changed (inspect fixed.yaml below to see every comment kept).
stury diff services.yaml fixed.yaml

# 4. Join the fixed YAML to a CSV table with SQL and render an aligned table.
stury --jq -c '.services[]' fixed.yaml | stury --from ndjson --sql --with owners=owners.csv --to table "SELECT o.owner, COUNT(*) AS services, SUM(s.replicas) AS replicas
    FROM input AS s JOIN owners AS o ON o.team = s.team
    GROUP BY o.owner ORDER BY replicas DESC"`,
  },

  {
    id: 'sq',
    group: 'Query',
    title: 'Stury Query (sq): query, update and check',
    files: ['services.yaml', 'owners.csv', 'server.toml'],
    script: `# sq is stury's default language: query YAML and join with CSV into an aligned table.
stury --with owners=owners.csv --to table '
  for s in input.services {
    join o in sources.owners on s.team == o.team
    yield { name: s.name, owner: o.owner, replicas: s.replicas }
  }' services.yaml

# Lossless sq update block: set a value and insert a sibling key while keeping comments & timestamps.
stury edit --sq 'set input.server.port = 9090; insert tls = true after input.server.port' server.toml

# Declarative assertions and warnings with exact file:line:col provenance.
stury check --sq '
  assert on input.server.port: input.server.port < 1024 else "privileged port expected"
  warn on input.server.host: not ends_with(input.server.host, ".example") else "placeholder host"
' server.toml

# Embed ~sq{...} directly inside a jq pipeline.
stury --jq -c '.services | ~sq{ for s in input where s.team == "core" { yield s.name } }' services.yaml`,
  },
  {
    id: 'jq',
    group: 'Query',
    title: 'jq 1.8.2 across JSON, YAML and CSV',
    files: ['countries.json', 'services.yaml', 'cities.csv'],
    script: `# Full jq 1.8.2 filter language on JSON.
stury --jq '.countries[] | select(.code == "NO")' countries.json

# The same filter language reads YAML; -r prints strings raw.
stury --jq -r '.services[] | select(.team == "core") | .name' services.yaml

# CSV infers numbers and booleans automatically; each row is an object keyed by header.
stury --jq -c 'select(.population > 500000) | {city, population}' cities.csv`,
  },
  {
    id: 'sql',
    group: 'Query',
    title: 'SQL, JSONPath and composed queries',
    files: ['cities.csv', 'countries.json', 'page.html'],
    script: `# Stateless --sql over CSV; input is the file on the command line.
stury --sql --to table "SELECT country, COUNT(*) AS cities, SUM(population) AS population
    FROM input GROUP BY country ORDER BY population DESC" cities.csv

# Compose jq and SQL: project nested JSON rows and join with a CSV table.
stury --jq -c '.countries[]' countries.json | stury --from ndjson --sql --with cities=cities.csv --to table "SELECT n.name, SUM(c.population) AS population
    FROM input AS n JOIN cities AS c ON c.country = n.code
    GROUP BY n.name ORDER BY population DESC"

# Embed ~sql{...} inside a jq pipeline.
stury --jq -s -r '~sql{SELECT country, SUM(population) AS pop FROM input GROUP BY country ORDER BY pop DESC} | .[] | "\\(.country): \\(.pop)"' cities.csv

# RFC 9535 JSONPath is another built-in query language.
stury --jsonpath '$.countries[?@.code == "NO"].name' countries.json`,
  },
  {
    id: 'peg',
    group: 'Query',
    title: 'Inline ~peg grammars for custom text',
    files: ['server.toml'],
    script: `# Parse an ad-hoc block config into typed JSON with an inline ~peg{...} grammar.
stury -n --sq '
  let g = ~peg{
    %skip := [ \\t\\r\\n]+
    block <- { name: ident, "{" rules: @[ stmt* ] "}" } !.
    stmt  <- { key: ident, val: ([0-9]+ :int / [^\\s;]+), ";" }
    ident := [a-z_]+
  };
  parse("server { listen 8080; upstream api:9000; }", g)
'

# Typed coercions (:int, :bool, :null) backtrack cleanly to the next choice on mismatch.
stury -n -c --sq '
  let g = ~peg{
    %skip := [ \\t]+
    items <- @[ item+ ] !.
    item  <- tok :int / tok :bool / tok :null / tok
    tok   := [^\\s]+
  };
  parse("42 on ~ 42px offline", g)
'

# Run a ~peg grammar directly over raw file text (-R -s).
stury -R -s -c --sq '
  let g = ~peg{
    %skip := ([ \\t\\r\\n] / "#" [^\\n]* / "[" [^\\n]*)+
    file  <- @[ pair* ] !.
    pair  <- { key: [a-z_]+, "=", val: [^\\n#]+ }
  };
  for p in parse(input, g) { yield { key: p.key, val: trim(p.val) } }
' server.toml`,
  },
  {
    id: 'css',
    group: 'Query',
    title: 'CSS selectors over HTML',
    files: ['page.html'],
    script: `# Extract matching link text with CSS display suffixes (text{}, attr{}, table{}).
stury --css 'a.story text{}' page.html

# Read an HTML attribute across all matching elements.
stury --css 'a.story attr{href}' page.html

# Render structured matches directly as JSON objects.
stury --css 'li a json{}' page.html`,
  },
  {
    id: 'xml',
    group: 'Query',
    title: 'XPath, XML attributes and namespaces',
    files: ['feed.xml'],
    script: `# Query namespaced XML directly with XPath 1.0 and --xpath-ns.
stury --xpath --xpath-ns atom=http://www.w3.org/2005/Atom '//atom:entry/atom:title/text()' feed.xml

# Extract XML attributes with XPath.
stury --xpath --xpath-ns atom=http://www.w3.org/2005/Atom 'string(//atom:entry/@id)' feed.xml

# Convert XML values directly to YAML.
stury fmt --to yaml feed.xml`,
  },
  {
    id: 'explain',
    group: 'Query',
    title: 'Query plans and jq statistics',
    files: ['services.yaml', 'cities.csv'],
    script: `# Inspect the vectorized query plan with --explain.
stury --explain --sql "SELECT country, SUM(population) AS pop FROM input GROUP BY country ORDER BY pop DESC" cities.csv

# Built-in jq statistics over YAML values.
stury --jq -c '[.services[].replicas | tonumber] | {count: length, sum: add, min: min, max: max}' services.yaml`,
  },

  {
    id: 'toml-yaml',
    group: 'Convert',
    title: 'TOML to YAML, comments kept',
    files: ['server.toml'],
    script: `# Comments and datetime types cross natively from TOML to YAML.
stury fmt --to yaml server.toml

# JSON holds neither; --facts-policy warn reports dropped format facts.
stury fmt --to json --facts-policy warn server.toml`,
  },
  {
    id: 'columnar',
    group: 'Convert',
    title: 'CSV, Apache Parquet and Arrow IPC',
    files: ['cities.csv'],
    script: `# Convert CSV to Apache Parquet and query the Parquet bytes with SQL.
stury fmt --to parquet cities.csv | stury --from parquet --sql --to table "SELECT country, SUM(population) AS population FROM input GROUP BY country ORDER BY population DESC"

# Round-trip through Apache Arrow IPC stream framing.
stury fmt --to arrow cities.csv | stury --from arrow --jq -c .`,
  },
  {
    id: 'spreadsheets',
    group: 'Convert',
    title: 'Excel (XLSX) and OpenDocument (ODS)',
    files: ['cities.csv'],
    script: `# Write an Excel .xlsx workbook, then query it directly with SQL.
stury fmt --to xlsx cities.csv > cities.xlsx
stury --sql --to table "SELECT country, SUM(population) AS population FROM input GROUP BY country ORDER BY population DESC" cities.xlsx

# Round-trip through OpenDocument Spreadsheet (.ods).
stury fmt --to ods cities.csv | stury --from ods --jq -c .`,
  },
  {
    id: 'binary',
    group: 'Convert',
    title: 'MessagePack, CBOR and JSON5',
    files: ['old.json', 'app.json5'],
    script: `# Binary output displays as a hex dump with its byte size (old.json is 60 bytes).
stury fmt --to msgpack old.json

# Convert to CBOR and back to JSON through a pipe.
stury fmt --to cbor old.json | stury --from cbor --jq -c .

# Normalize JSON5 (comments, unquoted keys, hex literals, trailing commas) to strict JSON.
stury fmt --from json5 --to json app.json5`,
  },
  {
    id: 'sty',
    group: 'Convert',
    title: 'Native .sty binary container',
    files: ['server.toml', 'cities.csv'],
    script: `# Pack TOML into a native .sty container (lossless CST/trivia preserved).
stury fmt --to sty server.toml > server.sty

# Inspect container metadata and schema in O(1) without decoding payloads.
stury inspect server.sty

# Pack tabular CSV into columnar .sty and query it directly with SQL.
stury fmt --to sty cities.csv > cities.sty
stury --sql --to table "SELECT country, SUM(population) AS population FROM input GROUP BY country ORDER BY population DESC" cities.sty`,
  },

  {
    id: 'edit-yaml',
    group: 'Edit & Format',
    title: 'Edit YAML and keep comments',
    files: ['deploy.yaml'],
    script: `# Only changed values are rewritten; untouched bytes and comments copy verbatim.
stury edit '.replicas = 5 | add(.ports[2]; 8443)' deploy.yaml

# --diff previews the unified diff without printing the whole file.
stury edit --diff '.replicas = 5 | add(.ports[2]; 8443)' deploy.yaml

# Redirect to a new file and inspect it under Files written.
stury edit '.image = "web:1.5"' deploy.yaml > deploy-next.yaml`,
  },
  {
    id: 'edit-jsonc',
    group: 'Edit & Format',
    title: 'Edit JSONC and apply JSON Patch',
    files: ['config.jsonc', 'old.json'],
    script: `# Comments stay intact and appended items match the array's formatting.
stury edit '.port = 9090 | add(.hosts[2]; "c")' config.jsonc

# Apply an inline RFC 6902 JSON Patch losslessly via CST.
stury patch '[{"op":"replace","path":"/port","value":9090},{"op":"remove","path":"/debug"}]' old.json`,
  },
  {
    id: 'config-formats',
    group: 'Edit & Format',
    title: 'Edit Java .properties and data-only Lua',
    files: ['app.properties', 'config.lua', 'old.json'],
    script: `# Lossless edit on Java .properties (bare keys, ':' separators, and '!' comments stay intact).
stury edit --from properties '.flag = "yes"' app.properties

# Query, format, and surgically edit data-only Lua 5.4 tables.
stury edit --from lua '.port = 9090 | add(.tls; true)' config.lua

# Convert JSON directly to a data-only Lua config table.
stury fmt --to lua old.json`,
  },
  {
    id: 'fmt',
    group: 'Edit & Format',
    title: 'Format, sort keys and check style',
    files: ['old.json'],
    script: `# Pretty-print with sorted keys (-S).
stury fmt -S old.json

# Unified diff for CI formatting checks (--diff).
stury fmt -S --diff old.json`,
  },

  {
    id: 'check',
    group: 'Check & Schemas',
    title: 'JSON Schema and CI reports',
    files: ['users.ndjson', 'user.schema.json'],
    script: `# Validate every NDJSON record against JSON Schema with exact line and column.
stury check --schema user.schema.json users.ndjson

# Emit GitHub Actions annotations.
stury check --report github --schema user.schema.json users.ndjson

# Emit a structured JSON report.
stury check --schema user.schema.json --report json users.ndjson`,
  },
  {
    id: 'ddl-xsd',
    group: 'Check & Schemas',
    title: 'SQL DDL and XML XSD schemas',
    files: ['users.ndjson', 'users.sql', 'order.xml', 'order.xsd'],
    script: `# Validate JSON/NDJSON records directly against a SQL CREATE TABLE DDL.
stury check --schema users.sql users.ndjson

# Validate XML elements and attributes against an XML Schema (XSD).
stury check --schema order.xsd order.xml`,
  },
  {
    id: 'project-ci',
    group: 'Check & Schemas',
    title: 'Project config (stury.toml) and CI reports',
    base: 'project/',
    files: ['stury.toml', 'deploy/web.yaml', 'deploy/worker.yaml', 'schemas/deploy.schema.json'],
    script: `# Validate stury.toml, then check the project tree using its [[rules]].
stury config --check
stury check .

# Emit GitHub Actions annotations and a SARIF v2.1.0 report across the project.
stury check --report github .
stury check --report sarif .`,
  },
  {
    id: 'infer-codegen',
    group: 'Check & Schemas',
    title: 'Infer schemas and generate typed models',
    files: ['users.ndjson', 'user.schema.json'],
    script: `# Infer a JSON Schema (with two-pass constraint tightening) from NDJSON records.
stury schema infer --two-pass users.ndjson

# Generate Rust structs with SturyDecode/SturyEncode derives from a JSON Schema.
stury schema codegen --target rust --name User user.schema.json

# Generate TypeScript interfaces or Python dataclasses from the same schema.
stury schema codegen --target ts --name User user.schema.json`,
  },
  {
    id: 'bad-records',
    group: 'Check & Schemas',
    title: 'Strict input, bad records and quarantine',
    files: ['events.ndjson'],
    script: `# Input is strict by default and stops at the malformed record with a caret snippet.
stury --jq -c '.id' events.ndjson

# --skip-bad reports bad records and continues.
stury --skip-bad --jq -c '.id' events.ndjson

# --quarantine saves every failed record and its diagnostic to a sidecar NDJSON file.
stury --skip-bad --quarantine bad.jsonl --jq -c '.id' events.ndjson 2>/dev/null`,
  },

  {
    id: 'diff',
    group: 'Compare',
    title: 'Cross-format diff and summary stats',
    files: ['old.json', 'new.json'],
    script: `# Convert new.json to YAML and compare values semantically across formats.
stury fmt --to yaml new.json > new.yaml
stury diff old.json new.yaml

# Print summary counts (+added, -removed, ~modified).
stury diff --stat old.json new.json`,
  },
  {
    id: 'patch',
    group: 'Compare',
    title: 'RFC 6902 JSON Patch round-trip',
    files: ['old.json', 'new.json'],
    script: `# Generate an RFC 6902 JSON Patch between two documents.
stury diff --emit-patch old.json new.json
stury diff --emit-patch old.json new.json > change.patch

# Apply the patch back to old.json to produce new.json.
stury patch change.patch old.json`,
  },
  {
    id: 'schema-evolution',
    group: 'Compare',
    title: 'Schema impact prover and migration plans',
    files: ['v1.schema.json', 'v2.schema.json'],
    script: `# Prove whether every value accepted by v1 still passes v2, or print a counterexample.
stury schema impact --mode backward v1.schema.json v2.schema.json

# Generate a phased migration plan between schema versions.
stury schema migrate v1.schema.json v2.schema.json`,
  },
];
