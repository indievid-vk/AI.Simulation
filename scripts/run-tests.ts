import { runTests } from "../src/sim/tests";

const results = runTests();
let failed = 0;
for (const r of results) {
  console.log(`${r.ok ? "PASS" : "FAIL"}  ${r.name}`);
  console.log(`      ${r.detail}`);
  if (!r.ok) failed += 1;
}
console.log(`\n${results.length - failed}/${results.length} тестов пройдено`);
if (failed > 0) process.exit(1);
