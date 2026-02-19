import { updateProposerBeliefs, updateResponderBeliefs, createInitialBeliefs } from "./belief_model.mjs";
import { chooseBotOffer, buildOfferGrid } from "./bot_proposer_policy.mjs";
import { decideBotResponse } from "./bot_responder_policy.mjs";
import { inferAmountFromShare, inferShareFromAmount } from "./data_loader.mjs";
import { RoundLogger } from "./logger.mjs";
import { MODES, resolvePayoffs } from "./payoff_engine.mjs";
import { DEFAULT_FITTED_PARAMS, PROPOSER_TYPES, RESPONDER_TYPES } from "./types.mjs";
import { argmaxBelief, roundTo } from "./utils.mjs";

export class RepeatedUltimatumSession {
  constructor(config = {}, fittedParams = DEFAULT_FITTED_PARAMS, rng = Math.random) {
    this.config = {
      mode: config.mode ?? MODES.HUMAN_RESPONDER,
      policyMode: config.policyMode === "nn" ? "nn" : "belief",
      rounds: Math.max(1, Number(config.rounds ?? 10)),
      stake: Number(config.stake ?? 200),
      wealth: config.wealth === 0 ? 0 : 1,
      proposerEpsilon: Number(config.proposerEpsilon ?? 0.08),
      proposerTemperature: Number(config.proposerTemperature ?? 0.1),
      proposerTrembleProb: Number(config.proposerTrembleProb ?? 0.03),
      responderTemperature: Number(config.responderTemperature ?? 0.08),
      responderTrembleProb: Number(config.responderTrembleProb ?? 0.03),
      beliefLearningRate: Number(config.beliefLearningRate ?? 0.85),
      beliefPullback: Number(config.beliefPullback ?? 0.02),
      offerGrid: config.offerGrid ?? buildOfferGrid({ stepShare: Number(config.offerStepShare ?? 0.025) }),
    };
    this.fittedParams = { ...DEFAULT_FITTED_PARAMS, ...fittedParams };
    if (this.config.policyMode === "nn" && !this.fittedParams.nnModel) {
      this.config.policyMode = "belief";
    }
    this.rng = rng;
    this.roundIndex = 1;
    this.cumulativePayoffs = { human: 0, bot: 0 };
    this.logger = new RoundLogger();
    this.pendingRound = null;

    this.anchorHumanResponderBeliefs = createInitialBeliefs(
      RESPONDER_TYPES,
      this.fittedParams.priors?.responder
    );
    this.anchorHumanProposerBeliefs = createInitialBeliefs(
      PROPOSER_TYPES,
      this.fittedParams.priors?.proposer
    );
    this.humanResponderBeliefs = { ...this.anchorHumanResponderBeliefs };
    this.humanProposerBeliefs = { ...this.anchorHumanProposerBeliefs };
    this.botResponderBeliefs = createInitialBeliefs(
      RESPONDER_TYPES,
      this.fittedParams.priors?.responder
    );
    this.debugState = {
      mode: this.config.mode,
      round: this.roundIndex,
      beliefs:
        this.config.mode === MODES.HUMAN_RESPONDER
          ? { ...this.humanResponderBeliefs }
          : { ...this.humanProposerBeliefs },
      inferredType:
        this.config.mode === MODES.HUMAN_RESPONDER
          ? argmaxBelief(this.humanResponderBeliefs).type
          : argmaxBelief(this.humanProposerBeliefs).type,
      policyMode: this.config.policyMode,
      proposerGrid: [],
      expectedAcceptProb: null,
    };
  }

  isComplete() {
    return this.roundIndex > this.config.rounds;
  }

  getProgress() {
    return {
      roundIndex: this.roundIndex,
      totalRounds: this.config.rounds,
      complete: this.isComplete(),
      cumulativePayoffs: { ...this.cumulativePayoffs },
    };
  }

  getLogRecords() {
    return [...this.logger.records];
  }

  getDebugState() {
    return {
      ...this.debugState,
      beliefs: { ...(this.debugState?.beliefs ?? {}) },
      proposerGrid: [...(this.debugState?.proposerGrid ?? [])],
    };
  }

  toCsv() {
    return this.logger.toCsv();
  }

  startRoundForHumanResponderMode() {
    if (this.config.mode !== MODES.HUMAN_RESPONDER) {
      throw new Error("startRoundForHumanResponderMode called in proposer mode.");
    }
    if (this.isComplete()) {
      throw new Error("Session is already complete.");
    }
    if (this.pendingRound) {
      return this.pendingRound;
    }

    const offerDecision = chooseBotOffer({
      stake: this.config.stake,
      wealth: this.config.wealth,
      roundIndex: this.roundIndex,
      responderBeliefs: this.humanResponderBeliefs,
      fittedParams: this.fittedParams,
      offerGrid: this.config.offerGrid,
      epsilon: this.config.proposerEpsilon,
      temperature: this.config.proposerTemperature,
      trembleProb: this.config.proposerTrembleProb,
      policyMode: this.config.policyMode,
      rng: this.rng,
    });

    this.pendingRound = {
      round: this.roundIndex,
      offerAmount: offerDecision.offerAmount,
      offerShare: offerDecision.offerShare,
      expectedAcceptProb: offerDecision.expectedAcceptProb,
      expectedValue: offerDecision.expectedValue,
      inferredType: offerDecision.inferredType,
      rationale: offerDecision.rationale,
      beliefsBefore: { ...this.humanResponderBeliefs },
      proposerGrid: offerDecision.debug.candidateEvaluations.map((item) => ({
        offerAmount: item.offerAmount,
        offerShare: item.offerShare,
        expectedAcceptProb: item.acceptProb,
        expectedValue: item.expectedValue,
      })),
    };
    this.debugState = {
      mode: this.config.mode,
      round: this.roundIndex,
      beliefs: { ...this.humanResponderBeliefs },
      inferredType: offerDecision.inferredType,
      policyMode: this.config.policyMode,
      proposerGrid: [...this.pendingRound.proposerGrid],
      expectedAcceptProb: offerDecision.expectedAcceptProb,
    };
    return this.pendingRound;
  }

  submitHumanResponse(accepted) {
    if (!this.pendingRound) {
      throw new Error("No pending round. Call startRoundForHumanResponderMode first.");
    }
    const actionAccepted = Boolean(accepted);
    const context = {
      offerShare: this.pendingRound.offerShare,
      stake: this.config.stake,
      wealth: this.config.wealth,
      roundIndex: this.roundIndex,
    };
    const beliefUpdate = updateResponderBeliefs({
      priorBeliefs: this.humanResponderBeliefs,
      accepted: actionAccepted,
      context,
      fittedParams: this.fittedParams,
      policyMode: this.config.policyMode,
      learningRate: this.config.beliefLearningRate,
      pullback: this.config.beliefPullback,
      pullbackPrior: this.anchorHumanResponderBeliefs,
    });
    this.humanResponderBeliefs = beliefUpdate.posterior;

    const payoffResult = resolvePayoffs({
      mode: this.config.mode,
      stake: this.config.stake,
      offerAmount: this.pendingRound.offerAmount,
      accepted: actionAccepted,
      cumulativePayoffs: this.cumulativePayoffs,
    });
    this.cumulativePayoffs = payoffResult.cumulative;

    const posteriorComment = `Observed human ${actionAccepted ? "accept" : "reject"}; posterior now ${
      beliefUpdate.inferred.type
    } (${roundTo(beliefUpdate.inferred.probability, 2)}).`;
    const combinedRationale = `${this.pendingRound.rationale} ${posteriorComment}`;

    this.logger.logRound({
      round: this.roundIndex,
      mode: this.config.mode,
      stake: this.config.stake,
      wealth: this.config.wealth,
      offer_amount: this.pendingRound.offerAmount,
      offer_share: roundTo(this.pendingRound.offerShare, 4),
      accept_reject: actionAccepted ? "accept" : "reject",
      bot_action: `offer_${this.pendingRound.offerAmount}`,
      bot_beliefs: JSON.stringify(this.humanResponderBeliefs),
      inferred_type: beliefUpdate.inferred.type,
      decision_rationale: combinedRationale,
      expected_accept_prob: roundTo(this.pendingRound.expectedAcceptProb, 4),
      expected_value: roundTo(this.pendingRound.expectedValue, 4),
      cumulative_payoffs: JSON.stringify(this.cumulativePayoffs),
    });

    const result = {
      round: this.roundIndex,
      accepted: actionAccepted,
      offerAmount: this.pendingRound.offerAmount,
      offerShare: this.pendingRound.offerShare,
      payoff: payoffResult,
      beliefs: this.humanResponderBeliefs,
      inferredType: beliefUpdate.inferred.type,
      rationale: combinedRationale,
    };
    this.debugState = {
      mode: this.config.mode,
      round: this.roundIndex,
      beliefs: { ...this.humanResponderBeliefs },
      inferredType: beliefUpdate.inferred.type,
      policyMode: this.config.policyMode,
      proposerGrid: [...(this.pendingRound.proposerGrid ?? [])],
      expectedAcceptProb: this.pendingRound.expectedAcceptProb,
    };

    this.pendingRound = null;
    this.roundIndex += 1;
    return result;
  }

  submitHumanOffer({
    offerAmount = null,
    offerShare = null,
    offerInputMode = "amount",
  }) {
    if (this.config.mode !== MODES.HUMAN_PROPOSER) {
      throw new Error("submitHumanOffer called in responder mode.");
    }
    if (this.isComplete()) {
      throw new Error("Session is already complete.");
    }

    let normalizedOfferAmount = offerAmount;
    let normalizedOfferShare = offerShare;
    if (offerInputMode === "share") {
      normalizedOfferAmount = inferAmountFromShare(Number(offerShare), this.config.stake);
      normalizedOfferShare = inferShareFromAmount(normalizedOfferAmount, this.config.stake);
    } else {
      normalizedOfferAmount = Math.max(0, Math.min(this.config.stake, Math.round(Number(offerAmount))));
      normalizedOfferShare = inferShareFromAmount(normalizedOfferAmount, this.config.stake);
    }

    if (normalizedOfferAmount === null || normalizedOfferShare === null) {
      throw new Error("Offer input is invalid.");
    }

    const proposerUpdate = updateProposerBeliefs({
      priorBeliefs: this.humanProposerBeliefs,
      observedOfferShare: normalizedOfferShare,
      context: {
        stake: this.config.stake,
        wealth: this.config.wealth,
        roundIndex: this.roundIndex,
      },
      learningRate: this.config.beliefLearningRate,
      pullback: this.config.beliefPullback,
      pullbackPrior: this.anchorHumanProposerBeliefs,
    });
    this.humanProposerBeliefs = proposerUpdate.posterior;

    const botDecision = decideBotResponse({
      offerShare: normalizedOfferShare,
      offerAmount: normalizedOfferAmount,
      stake: this.config.stake,
      wealth: this.config.wealth,
      roundIndex: this.roundIndex,
      proposerBeliefs: this.humanProposerBeliefs,
      responderBeliefs: this.botResponderBeliefs,
      fittedParams: this.fittedParams,
      policyMode: this.config.policyMode,
      temperature: this.config.responderTemperature,
      trembleProb: this.config.responderTrembleProb,
      rng: this.rng,
    });

    const payoffResult = resolvePayoffs({
      mode: this.config.mode,
      stake: this.config.stake,
      offerAmount: normalizedOfferAmount,
      accepted: botDecision.accepted,
      cumulativePayoffs: this.cumulativePayoffs,
    });
    this.cumulativePayoffs = payoffResult.cumulative;

    const proposerPosteriorComment = `Observed human offer ${roundTo(
      normalizedOfferShare * 100,
      1
    )}%; inferred proposer type ${proposerUpdate.inferred.type} (${roundTo(
      proposerUpdate.inferred.probability,
      2
    )}).`;
    const combinedRationale = `${proposerPosteriorComment} ${botDecision.rationale}`;

    this.logger.logRound({
      round: this.roundIndex,
      mode: this.config.mode,
      stake: this.config.stake,
      wealth: this.config.wealth,
      offer_amount: normalizedOfferAmount,
      offer_share: roundTo(normalizedOfferShare, 4),
      accept_reject: botDecision.accepted ? "accept" : "reject",
      bot_action: botDecision.botAction,
      bot_beliefs: JSON.stringify(this.humanProposerBeliefs),
      inferred_type: proposerUpdate.inferred.type,
      decision_rationale: combinedRationale,
      expected_accept_prob: roundTo(botDecision.expectedAcceptProb, 4),
      expected_value: roundTo(botDecision.expectedValue, 4),
      cumulative_payoffs: JSON.stringify(this.cumulativePayoffs),
    });

    const result = {
      round: this.roundIndex,
      offerAmount: normalizedOfferAmount,
      offerShare: normalizedOfferShare,
      accepted: botDecision.accepted,
      botDecision,
      payoff: payoffResult,
      beliefs: this.humanProposerBeliefs,
      inferredType: proposerUpdate.inferred.type,
      rationale: combinedRationale,
    };
    this.debugState = {
      mode: this.config.mode,
      round: this.roundIndex,
      beliefs: { ...this.humanProposerBeliefs },
      inferredType: proposerUpdate.inferred.type,
      policyMode: this.config.policyMode,
      proposerGrid: [],
      expectedAcceptProb: botDecision.expectedAcceptProb,
    };

    this.roundIndex += 1;
    return result;
  }
}
