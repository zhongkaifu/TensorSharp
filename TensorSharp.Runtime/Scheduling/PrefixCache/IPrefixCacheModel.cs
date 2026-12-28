// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

namespace TensorSharp.Runtime.Scheduling.PrefixCache;

/// <summary>How a cached end state reaches a request (§4.8).</summary>
public enum MaterializeOp : byte
{
    /// <summary>Copy the payload into the request's private holder; the payload stays cached.</summary>
    Clone,
    /// <summary>Re-key the payload to the request, zero copy; the payload leaves the cache.</summary>
    Donate,
}

/// <summary>Why a model dropped a payload behind the tree's back (DEC-23).</summary>
public enum InvalidationReason : byte { ModelBudgetEviction, NativeSlotReclaimed, BackendRecreated, TrimmedByModel }

/// <summary>
/// One materialization. <see cref="TargetTokens"/> below <see cref="PayloadTokens"/> means the
/// caller truncates at the first bind (the executor's pending truncation). RequiredContextTokens
/// is an optional, already fitted reservation for a clone, not its valid token count; the model never
/// truncates a payload in <see cref="IPrefixCacheModel.TryMaterialize"/> (P7). <see cref="Consumable"/> names the
/// payloads of <see cref="IPrefixCacheModel.RowSharers"/> the request may use up (its own conversation's, none of them
/// locked or being donated); null: none. <see cref="EndsPrompt"/>: the request's prompt ends at <see cref="TargetTokens"/>
/// (a retry of the payload's prompt: what it writes past it is its answer, not a prompt of its own).
/// </summary>
public readonly record struct MaterializeRequest(
    MaterializeOp Op, string PayloadKey, string TargetRequestId,
    int PayloadTokens, int TargetTokens, int RequiredContextTokens = 0, IReadOnlyList<string>? Consumable = null,
    bool EndsPrompt = false);

/// <summary>Where a model reports the payloads it still evicts itself (DEC-23).</summary>
public interface IPrefixPayloadSink
{
    /// <summary>Whether <paramref name="payloadKey"/> is a state the next request of <paramref name="cacheScope"/>
    /// (<see cref="SequenceState.CacheScope"/>) may continue: the newest its conversation left, or one on the way to it. Between
    /// steps, under the model's compute lock.</summary>
    bool IsStateOf(string payloadKey, string cacheScope) => false;

    /// <summary>On the worker thread, or between its steps under the model's compute lock (a request's media making
    /// room). MUST NOT mutate the tree; the coordinator appends to its deferred queue and applies the
    /// invalidation before its next tree read.</summary>
    void OnPayloadInvalidated(string payloadKey, InvalidationReason reason);

    /// <summary>Whether a checkpoint other requests started from has no file yet: they are written while no request runs, and gone
    /// before that, its prefix is computed again. A model that must release payloads itself takes the others first. False by
    /// default.</summary>
    bool AwaitsFile(string payloadKey) => false;
}

/// <summary>
/// The per-family prefix-cache contract (DESIGN §4.8). A family declares its rules in
/// <see cref="PrefixCacheCapabilities"/> and implements only the state operations below; the
/// Runtime evaluates the rules. Payload keys are tree-minted (<c>pc:{engine}:{serial}</c>) and
/// never equal a request id (I10).
///
/// <para>Threading: every member runs on the engine worker thread, between steps, except
/// <see cref="RunImportRead"/> (a lane thread, M7c).</para>
///
/// <para>Inert until attached: with prefix caching off the engine calls nothing here but
/// <see cref="GetPrefixCacheCapabilities"/> (I26), and a model behaves exactly as it did
/// before it implemented this interface until <see cref="AttachPrefixCache"/> is called.</para>
/// </summary>
public interface IPrefixCacheModel
{
    /// <summary>The capability record; read once at engine construction.</summary>
    PrefixCacheCapabilities GetPrefixCacheCapabilities();

    /// <summary>Tree mode only. The model stops self-evicting to fit its own budgets (it
    /// refuses instead) and reports any eviction it still performs through the sink.</summary>
    void AttachPrefixCache(IPrefixPayloadSink sink);

    /// <summary>Detach an engine after all its payloads have been released. Models
    /// resume their standalone retention policy when reused by a different host.</summary>
    void DetachPrefixCache() { }

    // ---- end states ----

    /// <summary>Deep copy of the request's ACTIVE cache (bound holder or primary) at its
    /// current length. Flushes device-authoritative state first (P20). The result is
    /// host-authoritative. The request's cache must be the active one.</summary>
    bool TryCaptureCopy(string requestId, string payloadKey, out PayloadFootprint footprint);

    /// <summary><see cref="TryCaptureCopy"/> copies any request's own cache, whether or not it is the active one (a
    /// model that keeps every request in a slot of its own): a prompt's end checkpoint may then wait for the step
    /// after the prompt's, its first token going out first.</summary>
    bool CapturesUnboundRequests => false;

    /// <summary>A checkpoint of the request's cache at its current length, as <see cref="TryCaptureCopy"/>. With
    /// <paramref name="mayShareRows"/> (an automatic checkpoint, never exported to a file) the model may keep only what the
    /// request's later steps change (its recurrent states) and share the cache rows below the length with the request,
    /// which never writes them again while the checkpoint lasts; a write below them invalidates the checkpoint
    /// (reported through the sink), never changes it. The model may bound how many of a conversation's own share one request's
    /// rows, dropping the oldest; those that <paramref name="servesOthers"/>, kept for other prompts than the conversation's next
    /// one, are the cache's alone to drop. A copy by default.</summary>
    bool TryCaptureCheckpoint(string requestId, string payloadKey, bool mayShareRows, out PayloadFootprint footprint, bool servesOthers = false)
        => TryCaptureCopy(requestId, payloadKey, out footprint);

    /// <summary><see cref="TryCaptureCheckpoint"/> with <c>mayShareRows</c> keeps only a request's recurrent states and shares
    /// its cache rows (the CUDA executor's slot-bound policies): an automatic checkpoint at a prompt's end costs a fixed set
    /// of states, not a copy of the prompt's rows. False by default: a checkpoint copies the request's cache.</summary>
    bool CheckpointsShareRows => false;

    /// <summary>Side-effect free. The cached payloads a request that adopts <paramref name="payloadKey"/> in place of their
    /// holder would use up (<see cref="TryCaptureCheckpoint"/>'s shared rows: the holder's end state and the longer
    /// checkpoints over them), so the coordinator can say which of them are the request's to consume
    /// (<see cref="MaterializeRequest.Consumable"/>); empty when adopting it uses up nothing, null when the rows' holder runs a
    /// request. Empty by default.</summary>
    IReadOnlyList<string>? RowSharers(string payloadKey) => Array.Empty<string>();

    /// <summary>The last <see cref="TryMaterialize"/> declined for want of device memory (the request should wait for a
    /// running one rather than prefill what it would have adopted). False by default.</summary>
    bool LastMaterializeWantedRoom => false;

    /// <summary>Move a finished or preempted request's private holder (or native slot) under
    /// <paramref name="payloadKey"/>. A <paramref name="length"/> below the holder's length
    /// truncates first, only where the family's truncation allows it. Zero copy.</summary>
    bool TryCaptureDonate(string requestId, string payloadKey, int length, out PayloadFootprint footprint);

    /// <summary>PrimaryResident conversion: adopt the primary cache and retain it under
    /// <paramref name="payloadKey"/>, zero copy of K/V (the model allocates a fresh primary).
    /// Only when <see cref="PrefixCacheCapabilities.AdoptPrimaryOnDisplacement"/>.</summary>
    bool TryConvertPrimary(string payloadKey, int length, out PayloadFootprint footprint);

    /// <summary>Side-effect free. Measures the exact live primary as a retained end state, before
    /// conversion allocates its replacement. False means this family does not provide a measurement;
    /// conversion then uses the existing best-effort path.</summary>
    bool TryMeasurePrimaryEndState(int length, out PayloadFootprint footprint)
    {
        footprint = default;
        return false;
    }

    /// <summary>Clone: copy the payload into the request's private holder, settling a
    /// device-dirty payload first (the rows behind the target are the model's to leave out). Donate: re-key payload → request.
    /// Neither binds.</summary>
    bool TryMaterialize(in MaterializeRequest request);

    /// <summary>Admission rollback of a Donate: re-key request → payload (the holder was never bound).</summary>
    bool TryReturnDonation(string requestId, string payloadKey);

    /// <summary>Side-effect free. False means the payload is invalid for this target (P21).</summary>
    bool CanMaterialize(string payloadKey, int payloadTokens, int targetTokens);

    /// <summary>Side-effect free. Whether the primary cache, holding <paramref name="cachedTokens"/>
    /// tokens, can rewind to <paramref name="targetTokens"/>. The tree asks only for a primary it keeps
    /// past the donation slack, where the family's declared rules cannot vouch for the depth (DeepSeek
    /// V4.1 reaches it only from the checkpoint its slot took at the last prompt boundary). True by
    /// default: the execution-time <c>TryTruncateKVCache</c> still decides, and a refusal there
    /// re-prefills.</summary>
    bool CanRewindPrimary(int cachedTokens, int targetTokens) => true;

    /// <summary>Batched and idempotent (unknown keys are ignored). Recycles into holder pools
    /// where possible and issues at most one decode-graph reset per call (DEC-24).</summary>
    void ReleasePayloads(ReadOnlySpan<string> payloadKeys, ReleaseReason reason);

    /// <summary>What a cached payload holds and charges. <c>default</c> for an unknown key.</summary>
    PayloadFootprint MeasureEndState(string payloadKey);

    /// <summary>Bytes a clone of <paramref name="payloadKey"/> truncated to
    /// <paramref name="targetTokens"/> would allocate (the pre-clone budget check).</summary>
    ResourceVector EstimateCloneBytes(string payloadKey, int targetTokens);

    /// <summary>Fit a request's prefill reservation before estimating and allocating a clone that goes on from
    /// <paramref name="targetTokens"/>.
    /// The returned hint is frozen for both operations; zero preserves the compact-clone policy.
    /// A positive result promises that materialization takes this reservation, so the caller
    /// skips its later PrepareForPrefill. This method is side-effect free and must not allocate cache storage.</summary>
    int ResolveCloneReservationTokens(string payloadKey, int targetTokens, int requiredContextTokens) => 0;

    /// <summary>Estimate the clone with the same fitted reservation passed to materialization.
    /// Families without reservation-aware clones keep their existing allocation policy.</summary>
    ResourceVector EstimateCloneBytes(string payloadKey, int targetTokens, int requiredContextTokens)
        => EstimateCloneBytes(payloadKey, targetTokens);

    // ---- pages (class P, M7a) ----

    /// <summary>Copy model-paged (A2) rows of <paramref name="blockIds"/> into a fresh private
    /// holder of <paramref name="requestId"/> covering <paramref name="tokens"/> tokens.</summary>
    bool TryCopyPagedToHolder(ReadOnlySpan<int> blockIds, int tokens, string requestId);

    // ---- persistence (Persistable only) ----

    bool TryExport(string payloadKey, System.IO.Stream destination);

    /// <summary>
    /// Worker: <see cref="TryExport"/> a piece at a time, for an engine with nothing to run: each step writes one, so a
    /// request that arrives meanwhile waits for one at most. A step gives false, and is the last, when the payload is gone
    /// (released between two steps) or cannot be exported. Null when the model exports a payload whole.
    /// </summary>
    IEnumerator<bool>? ExportInPieces(string payloadKey, System.IO.Stream destination) => null;

    /// <summary>Create <paramref name="payloadKey"/> from an export of the same model; false and
    /// nothing created when the bytes do not describe <paramref name="tokens"/> tokens of this model.</summary>
    bool TryImport(string payloadKey, int tokens, System.IO.Stream source, out PayloadFootprint footprint);

    // ---- lanes (M7c; OffThreadImportRead only) ----

    /// <summary>Worker: allocate an unbound import destination.</summary>
    bool TryBeginImport(int tokens, out object? importTicket);
    /// <summary>Lane thread: host memcpy only.</summary>
    bool RunImportRead(object importTicket, System.IO.Stream source);
    /// <summary>Worker: publish the imported destination under <paramref name="payloadKey"/>.</summary>
    bool TryCommitImport(object importTicket, string payloadKey, out PayloadFootprint footprint);
    /// <summary>Worker: free an import that will not be committed.</summary>
    void AbortImport(object importTicket);

    // ---- memory ----

    /// <summary>Spare bytes of <paramref name="cls"/>; −1 when unknown.</summary>
    long QuerySpareBytes(ResourceClass cls);

    /// <summary>Spare bytes of every class at once (<paramref name="perClass"/>[i] for class i), as
    /// <see cref="QuerySpareBytes(ResourceClass)"/> gives them: a model whose classes share one query (the device's free
    /// memory) asks it once.</summary>
    void QuerySpareBytes(long[] perClass)
    {
        for (int i = 0; i < perClass.Length; i++) perClass[i] = QuerySpareBytes((ResourceClass)i);
    }

    /// <summary>Bytes the machine is short of now, which the cached payloads give back first; 0 when it is
    /// not. A spare figure measured after a payload was allocated never falls below it, so a host whose
    /// payloads share memory with everything else (a Mac: the model's weights, the GPU's buffers, other
    /// programs) needs this to evict before it swaps. 0 by default.</summary>
    long QueryHostMemoryDeficitBytes() => 0;

    /// <summary>How much of <see cref="QueryHostMemoryDeficitBytes"/> the machine can stand while requests keep coming: up to
    /// it the conversations being served side by side keep the states their next turns continue from, which would otherwise be
    /// computed again within moments, into memory of the same size. 0 by default: only the conversation that runs next keeps
    /// its own.</summary>
    long ToleratedMemoryDeficitBytes() => 0;

    /// <summary>Whether the model makes a capture's room itself, releasing payloads where that reaches it (each reported,
    /// <see cref="IPrefixPayloadSink.OnPayloadInvalidated"/>): a capture it then declines is not tried again after the cache gives
    /// up its oldest payload, which would only lose that one too. False by default.</summary>
    bool MakesRoomForCaptures => false;

    /// <summary>Before evicting a prefix under memory pressure, give back unused compute scratch if the model
    /// can reclaim it between steps. True when memory may have changed and the deficit should be measured again.
    /// Kept and running request state must remain intact.</summary>
    bool TryReleaseIdleScratchForPrefixCache() => false;
}

/// <summary>Debug and test visibility into a model's payload ownership (I10, I14, I22).</summary>
public interface IPrefixCacheModelDiagnostics
{
    /// <summary>Keys of every cached payload the model holds (retained holders, checkpoints, native slots).</summary>
    IReadOnlyCollection<string> RetainedPayloadKeys { get; }
    /// <summary>Per-request private holders (or native slots) that are not cached payloads.</summary>
    int PrivateHolderCount { get; }
    /// <summary>Tokens in the primary (single-stream) cache.</summary>
    int PrimaryCacheLength { get; }
    /// <summary>Decode-graph resets issued since load (<c>ModelBase.DecodeGraphResets</c>).</summary>
    long DecodeGraphResets { get; }
    /// <summary>The last <see cref="IPrefixCacheModel.TryCaptureDonate"/> kept a copy of the request's holder rather than
    /// the holder itself (the retention log names it); false after one that donated or failed. False by default.</summary>
    bool LastRetentionCopied => false;
}
