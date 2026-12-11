/**
 * PROJECT ATLAS — Level 2 Black Box Query & Retrieval CLI
 *
 * Loads persisted `handover.json` from disk and supports keyword/topic search
 * across verified facts, contradictions, and open questions.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const HANDOVER_JSON_PATH = path.join(__dirname, 'handover.json');

export function loadHandover(jsonPath = HANDOVER_JSON_PATH) {
  if (!fs.existsSync(jsonPath)) {
    throw new Error(`Handover store not found at ${jsonPath}. Run ingest.js first.`);
  }
  return JSON.parse(fs.readFileSync(jsonPath, 'utf8'));
}

export function searchBlackBox(query, handover = loadHandover()) {
  const q = (query ?? '').trim().toLowerCase();
  if (!q) {
    return { query, totalMatches: 0, verifiedFacts: [], outdatedOrContradicted: [], openQuestions: [] };
  }

  const matchesText = (obj) => JSON.stringify(obj).toLowerCase().includes(q);
  const verifiedFacts = handover.verifiedFacts.filter(matchesText);
  const outdatedOrContradicted = handover.outdatedOrContradicted.filter(matchesText);
  const openQuestions = handover.openQuestions.filter(matchesText);

  return {
    query,
    totalMatches: verifiedFacts.length + outdatedOrContradicted.length + openQuestions.length,
    verifiedFacts,
    outdatedOrContradicted,
    openQuestions,
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const query = process.argv.slice(2).join(' ') || 'speedScale';
  const res = searchBlackBox(query);
  console.log(JSON.stringify(res, null, 2));
}
