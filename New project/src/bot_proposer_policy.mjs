import { beliefWeightedAcceptProbability } from "./belief_model.mjs";
import { argmaxBelief, clamp, formatShare, roundCurrency, roundTo, sampleCategorical, softmax } from "./utils.mjs";

export function buildOfferGrid({
  minShare = 0,
  maxShare = 0.5,
  stepShare = 0.025,
} = {}) {
  const grid = [];
  const safeStep = Math.max(stepShare, 0.001);
  for (let share = minShare; share <= maxShare + 1e-9; share += safeStep) {
    grid.push(roundTo(clamp(share, 0, 1), 4));
  }
  return grid;
}

export function chooseBotOffer({
  stake,
  wealth,
  roundIndex,
  responderBeliefs,
  fittedParams,
  policyMode = "belief",
  offerGrid = buildOfferGrid(),
  epsilon = 0.08,
  temperature = 0.1,
  trembleProb = 0.03,
  rng = Math.random,
}) {
  const candidateEvaluations = offerGrid.map((gridShare) => {
    const offerAmount = roundCurrency(stake * gridShare);
    const offerShare = clamp(offerAmount / stake, 0, 1);
    const acceptProb = beliefWeightedAcceptProbability({
      responderBeliefs,
      fittedParams,
      policyMode,
      context: {
        offerShare,
        stake,
        wealth,
        roundIndex,
      },
    });
    const expectedValue = (stake - offerAmount) * acceptProb;
    return {
      offerAmount,
      offerShare,
      acceptProb,
      expectedValue,
    };
  });

  const expectedValues = candidateEvaluations.map((candidate) => candidate.expectedValue);
  const maxExpectedValue = Math.max(...expectedValues);
  const bestCandidate = candidateEvaluations.find(
    (candidate) => candidate.expectedValue === maxExpectedValue
  );

  let selectedIndex = 0;
  let trembleUsed = false;
  let explorationUsed = false;
  if (rng() < trembleProb) {
    selectedIndex = Math.floor(rng() * candidateEvaluations.length);
    trembleUsed = true;
  } else if (rng() < epsilon) {
    selectedIndex = Math.floor(rng() * candidateEvaluations.length);
    explorationUsed = true;
  } else {
    const weights = softmax(expectedValues, temperature);
    selectedIndex = sampleCategorical(weights, rng);
  }

  const selected = candidateEvaluations[selectedIndex];
  const topBelief = argmaxBelief(responderBeliefs);
  let rationale = `Belief ${roundTo(topBelief.probability, 2)} ${topBelief.type}; offer ${formatShare(
    selected.offerShare
  )} gives accept prob ${roundTo(selected.acceptProb, 2)} and EV ${roundTo(
    selected.expectedValue,
    2
  )} (best EV ${roundTo(maxExpectedValue, 2)}).`;
  if (explorationUsed) {
    rationale = `Belief ${roundTo(topBelief.probability, 2)} ${topBelief.type}; offer ${formatShare(
      selected.offerShare
    )} sampled via epsilon exploration (${roundTo(epsilon, 2)}).`;
  }
  if (trembleUsed) {
    rationale = `Belief ${roundTo(topBelief.probability, 2)} ${topBelief.type}; tremble draw (${roundTo(
      trembleProb,
      2
    )}) triggered non-optimal offer ${formatShare(selected.offerShare)}.`;
  }

  return {
    ...selected,
    botAction: `propose_${selected.offerAmount}`,
    expectedAcceptProb: selected.acceptProb,
    expectedValue: selected.expectedValue,
    inferredType: topBelief.type,
    rationale,
    debug: {
      bestCandidate,
      candidateEvaluations,
      trembleUsed,
      explorationUsed,
    },
  };
}
