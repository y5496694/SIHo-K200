#!/usr/bin/env python3
"""Check expected per-PD work from the dense runner's JSON or JSONL report.

This checks operation counts. Independent guard telemetry confirms physical work.
"""
import json
from argparse import ArgumentParser
from math import isclose,isfinite
from pathlib import Path
from sys import float_info


def check(condition,error):
    if not condition:
        raise ValueError(error)


def _counters(record,names):
    # bool and integral floats compare equal to integer operation counts.
    for key in names:
        if key in record:
            check(type(record[key]) is int and record[key]>=0,'invalid counter '+key)


def _validate_fields(info):
    check(isinstance(info,dict) and info.get('backend')=='dense27-kl1-2pd',
          'a live K200 receipt is required')
    check({'prompt_tokens','output_tokens','eog','token_ids','context','split','tp_ffn','pds'}<=info.keys(),
          'missing receipt fields')
    _counters(info,('prompt_tokens','output_tokens','context','split','retained_tokens','session_tokens',
                    'turn','batch','prefill_blocks','batched_tokens','wide_blocks','vocab_tiles_per_pd',
                    'mtp_depth','draft_proposed','draft_accepted','verify_calls','verify_rows',
                    'draft_steps','cache_rows','cache_batches','cache_grouped','cached_tokens',
                    'saved_prefix_tokens'))
    for key in ('eog','tp_ffn','paired','state_reset','chat','tp_vocab','batched_attention',
                'batched_state','combined_qkv','paired_state','parallel_norm','rope_batch','attention_16'):
        check(type(info.get(key,False)) is bool,'invalid flag '+key)
    check(info.get('turn',1)>0 and info.get('greedy',True) is True and
          not (info['tp_ffn'] and info.get('paired')),'invalid turn or decoding mode')
    if 'model' in info:
        check(isinstance(info['model'],str) and info['model'].strip(),'invalid model name')
    check(isinstance(info.get('answer',''),str),'invalid answer')
    ids=info['token_ids']
    check(type(ids) is list and len(ids)==info['output_tokens'] and
          all(type(i) is int and 0<=i<248320 for i in ids),'token IDs')
    check(type(info['pds']) is list and len(info['pds'])==2,'topology')
    fields={'device','cl','q4','q6','ffn'}
    if 'batch' in info:
        check({'prefill_blocks','batched_tokens'}<=info.keys(),'missing prefill counters')
        fields.update(('projection_batches','ffn_batches'))
    for pd in info['pds']:
        check(isinstance(pd,dict) and fields<=pd.keys(),'missing device counters')
        _counters(pd,fields|{'segments','tracked_bytes'})
    draft={'draft_proposed','draft_accepted','verify_calls','verify_rows','draft_steps'}
    if info.get('mtp_depth'):
        check(draft<=info.keys(),'missing draft counters')
    else:
        check(not draft.intersection(info),'draft counters without MTP')
    cache={'cache_rows','cache_batches','cache_grouped'}
    if cache.intersection(info):
        check(info.get('mtp_depth') and cache<=info.keys(),'incomplete draft cache counters')
    for key in ('setup_s','elapsed_s','prefill_s','post_first_s','post_first_tps'):
        value=info.get(key,0)
        if key=='post_first_tps' and value is None:
            continue
        check(type(value) in (int,float) and 0<=value<=float_info.max,'invalid measurement '+key)
    if 'post_first_s' in info and 'post_first_tps' in info:
        rate,seconds=info['post_first_tps'],info['post_first_s']
        if len(ids)<2 or not seconds:
            check(rate is None,'unexpected throughput without a decode interval')
        else:
            check(rate is not None and isclose(rate,(len(ids)-1)/seconds,rel_tol=1e-5),
                  'inconsistent post-first throughput')


def verify(info, *, allow_extended_proposals=False):
    _validate_fields(info)
    check(info.get('output_type') in ('Q4_0','Q6_K'),'unknown vocabulary projection')
    count=len(info['token_ids'])
    predictions=count+int(info['eog'])
    tokens=info['prompt_tokens']+predictions-1
    check(0<predictions<=tokens<=info['context'],'invalid token counts')
    retained=info.get('retained_tokens',0)
    reset=info.get('state_reset',True)
    check(0<=retained and retained+tokens<info['context'] and
          retained+tokens==info.get('session_tokens',tokens),'session position')
    check(reset==(retained==0) and (reset or info.get('chat')),'recurrent reset')
    split=info['split']
    tp=info['tp_ffn']
    check(1<=split<64,'topology')
    batch=info.get('batch',1)
    check(1<=batch<=16 and (batch==1 or tp),'prompt batch configuration')
    wide=info.get('prefill_batch',batch)
    check(type(wide) is int and (wide==batch or (wide in (64,128) and wide<=info['context'] and
          batch==8 and info.get('tp_attention') and info.get('tp_output'))),'wide block size')
    check(isinstance(info.get('matrix_owners',False),bool) and
          (not info.get('matrix_owners') or wide==128),'matrix owner mode')
    check(isinstance(info.get('fast_prefill',False),bool) and
          (not info.get('fast_prefill') or info.get('matrix_owners')),'two-way prefill')
    tp_query=info.get('tp_query',False)
    tiles=info.get('vocab_tiles_per_pd',4 if info.get('tp_vocab') else 0)
    check(tiles in ((4,13,15) if info.get('tp_vocab') else (0,)),'vocabulary tile count')
    check(isinstance(tp_query,bool),'query split flag')
    for key in ('tp_output','tp_compact','shard_argmax','tp_attention','tp_gdn'):
        check(isinstance(info.get(key,False),bool) and (not info.get(key) or tp_query),key+' needs TP')
    check(isinstance(info.get('packed_gdn',False),bool) and
          (not info.get('packed_gdn') or info.get('gdn_pair')),'packed GDN mode')
    check(isinstance(info.get('gdn_pair',False),bool) and
          (not info.get('gdn_pair') or info.get('tp_gdn')),'GDN pair mode')
    parallel=info.get('parallel_kv',False)
    check(isinstance(parallel,bool) and (not parallel or info.get('tp_attention')),
          'parallel KV needs split attention')
    kv_bf16=info.get('kv_bf16',False)
    check(type(kv_bf16) is bool and (not kv_bf16 or
          (parallel and info.get('tp_gdn') and info.get('tp_compact'))),'invalid BF16 KV profile')
    kv_q8=info.get('kv_q8',False)
    check(type(kv_q8) is bool and (not kv_q8 or (not kv_bf16 and 'shared_kv' in info and
          parallel and info.get('tp_gdn') and info.get('tp_compact'))),'invalid Q8 KV profile')
    draft_bf16=info.get('draft_kv_bf16',False)
    check(type(draft_bf16) is bool and
          draft_bf16==(kv_q8 and bool(info.get('mtp_depth')) and info['context']>14336),
          'invalid BF16 draft KV profile')
    compressed=kv_bf16 or kv_q8
    shared_kv=info.get('shared_kv',False)
    check(type(shared_kv) is bool and (not shared_kv or (compressed and wide>=64)),'invalid shared KV workspace')
    limit=8192 if kv_bf16 else (4096 if tp_query else 2048)
    if 'shared_kv' in info and compressed:
        check(shared_kv==(wide>=64),'missing shared KV workspace')
        limit=9216 if info.get('mtp_depth') else 14336
        if kv_q8:
            limit=16384
    check(32<=info['context']<=limit,'context range')
    check(not tp_query or (tp and split==32 and batch<=8 and info['output_type']=='Q4_0'),
          'unsupported split query configuration')
    cached=info.get('cached_tokens',0)
    saved=info.get('saved_prefix_tokens',0)
    live=info.get('continued_chat',False)
    check(isinstance(live,bool) and (not live or
          (cached>0 and not saved and not retained and not info.get('chat') and info.get('turn',0)>1)),
          'invalid live continuation')
    doc=info.get('document_prefix_tokens',0)
    check(not draft_bf16 or not doc,'compact draft does not support prefix checkpoints')
    check(type(doc) is int and 0<=doc<info['prompt_tokens'] and not (doc and cached),
          'invalid document token boundary')
    fixed=info.get('fixed_document',False)
    check(type(fixed) is bool and (not fixed or
          (not live and (cached or (saved and doc>=96)))),'invalid fixed document')
    check(type(cached) is int and type(saved) is int and min(cached,saved)>=0 and
          (not cached or not saved) and (live or (cached+saved)%batch==0) and cached+saved<info['prompt_tokens'],
          'invalid prefix length')
    disk=('document_cache','document_io_s','document_open_s','document_commit_s','document_bytes')
    if any(k in info for k in disk):
        check(all(k in info for k in disk) and info.get('turn')==1 and fixed and
              batch==8 and info.get('tp_attention') and info.get('tp_gdn') and
              ((cached and info['document_cache']=='read') or (saved and info['document_cache']=='write')),
              'invalid document checkpoint operation')
        length=cached+saved
        size=2*48*(24*128*128+15360)*4+length*(4+32*(1152 if kv_q8 else 2048 if kv_bf16 else 4096))
        if info.get('mtp_depth'):
            size+=5120*4+length*8192
        check(type(info['document_bytes']) is int and size==info['document_bytes'],
              'invalid document checkpoint size')
        for key in disk[1:-1]:
            check(type(info[key]) in (int,float) and isfinite(info[key]) and info[key]>=0,
                  'invalid document checkpoint timing')
        check(info['document_io_s']<=info['prefill_s']+0.001 and
              info['document_open_s']+info['document_commit_s']<=info['elapsed_s']+0.001,
              'inconsistent document checkpoint timing')
    tail_min=info.get('prefix_tail_min',32)
    check(type(tail_min) is int and (tail_min==32 or
          (tail_min==24 and saved and not doc and wide>batch and
           24<=info['prompt_tokens']%wide<32)),'invalid prefix tail')
    if (cached or saved) and not live:
        if compressed:
            capacity=8192 if info.get('mtp_depth') else 12288
            if kv_q8:
                capacity=12288 if info.get('mtp_depth') else 16384
            if wide>64 and info.get('mtp_depth') and (not shared_kv or info['mtp_depth']<=3):
                capacity=11264 if kv_q8 else 7168
            check(info['context']<=capacity,'compact KV capacity')
        check(tp_query and not info.get('chat') and reset,'prefix mode')
        minimum=64 if wide==64 and not fixed else 96//batch*batch
        check(cached+saved>=minimum,'prefix shorter than minimum checkpoint')
        check(fixed or not cached or cached%wide==0 or info['prompt_tokens']//wide*wide<=cached,
              'prefix matrix width changed')
        if saved:
            boundary=(doc or info['prompt_tokens']-tail_min)//batch*batch
            if not fixed and boundary<info['prompt_tokens']//wide*wide:
                boundary=boundary//wide*wide
            check(info['prompt_tokens']>=128 and saved==boundary,
                  'invalid prefix checkpoint boundary')
    prompt=info['prompt_tokens']-cached
    if cached:
        tokens-=cached
        reset=False
    half=info.get('half_block',False)
    # A --document miss has two independently tiled spans. Its hit only
    # steps through the second span. Both spans may end in a 64-row tile.
    spans=(saved,prompt-saved) if fixed and saved else (prompt,)
    halves=[int(wide==128 and n%128>=64 and (fixed or bool(half))) for n in spans]
    check(type(half) is bool and half==any(halves) and
          (not half or fixed or ((not cached or live) and not saved)),'64-row tail')
    full=[n//wide if wide>batch else 0 for n in spans]
    large=sum(full)+sum(halves)
    tiles_per_span=[blocks*wide+tail*64 for blocks,tail in zip(full,halves)]
    covered=sum(tiles_per_span)
    check(info.get('wide_blocks',0)==large,'wide prefill count')
    extra=covered//batch-large
    blocks=large+(prompt-covered+batch-1)//batch
    grouped=0 if batch==1 else blocks-int(prompt%batch==1)
    grouped_tokens=0 if batch==1 else prompt-int(prompt%batch==1)
    if 'batch' in info:
        check(info['prefill_blocks']==blocks,'prefill block count')
        check(info['batched_tokens']==grouped_tokens,'batched prompt token count')
    depth=info.get('mtp_depth',0)
    vocab_mode=info.get('vocab_mode',0)
    score_pairs=info.get('score_pairs',0)
    wasted=info.get('wasted_scores',0)
    check(type(vocab_mode) is int and vocab_mode in (0,1,2) and
          (not vocab_mode or (tiles==15 and tp_query and info.get('shard_argmax'))) and
          (vocab_mode!=2 or (depth and 'score_pairs' in info)),'invalid vocabulary mode')
    check(type(score_pairs) is int and type(wasted) is int and 0<=wasted<=score_pairs and
          ('score_pairs' in info)==('wasted_scores' in info) and
          (not score_pairs or vocab_mode==2),'invalid paired vocabulary counts')
    check(type(info.get('adaptive_mtp',False)) is bool and
          (not info.get('adaptive_mtp') or depth==5 or (depth==7 and ('lookup_calls' in info or allow_extended_proposals))),'adaptive MTP mode')
    fast_cache=info.get('mtp_cache',False)
    check(type(fast_cache) is bool and (not fast_cache or
          (depth and info.get('combined_qkv') and info.get('parallel_norm') and info.get('rope_batch'))),
          'MTP cache mode')
    kv_only=info.get('mtp_kv_only',False)
    check(type(kv_only) is bool and (not kv_only or (fast_cache and 'cache_batches' in info)),
          'MTP K/V-only mode')
    check(('journal_commits' in info)==('pending_updates' in info) and
          ('journal_commits' not in info or depth),'journal fields require MTP')
    check(not (depth and info.get('tp_gdn')) or 'journal_commits' in info,
          'split GDN verification requires journal counters')
    direct_keys=('lookup_direct_calls','lookup_direct_proposed','lookup_direct_accepted')
    dc=dp=da=0
    if any(k in info for k in direct_keys):
        dc,dp,da=(info.get(k) for k in direct_keys)
        check('lookup_calls' in info and all(type(v) is int for v in (dc,dp,da)) and dc>=0 and
              2*dc<=dp<=depth*dc and 0<=da<=dp and (not dc or kv_only),'direct lookup counters')
    lookup=info.get('lookup_proposed',0)
    if any(key in info for key in ('lookup_calls','lookup_proposed','lookup_accepted')):
        lc=info.get('lookup_calls')
        la=info.get('lookup_accepted')
        check(depth>=2 and all(type(v) is int for v in (lc,lookup,la)) and
              'lookup_proposed' in info and 0<=lc<=info['verify_calls'] and
              dc<=lc and lc-dc<=lookup-dp<=(depth-1)*(lc-dc) and
              da<=la<=min(lookup-dp+da,info['draft_accepted']),'lookup accounting')
        # A rejected first proposal discards at least one copy. Conversely,
        # each accepted first proposal can carry at most depth-1 copies.
        accepted_learned=info['draft_accepted']-la
        check(accepted_learned>=lc-dc-((lookup-dp)-(la-da)) and la-da<=accepted_learned*(depth-1),
              'lookup acceptance without a verified first proposal')
        # An indirect lookup follows exactly one learned proposal. Only calls
        # without a match can use more, up to five in adaptive mode.
        learned=info['draft_proposed']-lookup
        limit=min(depth,5) if info.get('adaptive_mtp') else depth
        check(info['verify_calls']-dc<=learned<=lc-dc+limit*(info['verify_calls']-lc),
              'lookup draft count')
        # The first high-margin pair is always scored. A rejected first
        # proposal discards its second score, even if no copy was accepted.
        if vocab_mode==2:
            check(score_pairs>=lc and wasted>=lc-accepted_learned-da,
                  'lookup score pairs')
    proposed=accepted=cache=cache_groups=cache_blocks=0
    committed=tokens
    if depth:
        check(depth in range(1,8) and (depth<=3 or info.get('tp_gdn')) and tp_query and batch>=max(3,depth+1),'invalid MTP profile')
        proposed=info['draft_proposed']
        accepted=info['draft_accepted']
        calls=info['verify_calls']
        rows=info['verify_rows']
        tail=predictions-1-calls-accepted
        check(0<=accepted<=proposed and calls<=proposed<=depth*calls and
              rows==calls+proposed and tail in (0,1),'inconsistent MTP tree')
        if dc:
            # Direct copies always use the full available draft width.
            # Only the final budget window can be shorter. A rejection
            # disables further direct offers for the next 96 accepted IDs.
            last=dp-depth*(dc-1)
            check(2<=last<=depth,'direct lookup width')
            if last<depth and da==dp:
                check(not tail and info.get('pending_updates',last)==last,'direct lookup ending')
        # Every used second row follows an accepted proposal. At most
        # one unused second row can precede rollback in a verification.
        check(wasted<=min(calls,proposed-accepted) and score_pairs-wasted<=accepted and
              2*score_pairs<=calls+accepted+wasted and score_pairs<=calls*((depth+1)//2),
              'paired vocabulary counts exceed the verification prefix')
        if 'journal_commits' in info:
            commits,pending=info['journal_commits'],info['pending_updates']
            check(type(commits) is int and type(pending) is int and
                  0<=commits<=int(retained>0 or live)+int(tail and accepted>0),'draft journal commits')
            # Ordinary decode commits the preceding verified prefix and
            # never queues new updates. Otherwise the final block contributes
            # at least the accepted rows not covered by earlier blocks.
            low=0 if tail or not calls else max(0,accepted-depth*(calls-1))
            check(low<=pending<=(0 if tail else min(accepted,depth)),'draft journal tail')
        cache=prompt+accepted+tail+dc
        check(proposed-lookup>=calls-dc and accepted-info.get('lookup_accepted',0)<=proposed-lookup,
              'draft count excluding lookup')
        check(cache+proposed-lookup==info['draft_steps'],'missing draft evaluations')
        # Older runs did not include the number of two-row KV refreshes.
        # In those records, infer them from the extra PD1 projection calls.
        cache_groups=info.get('cache_batches',
            (info['pds'][1]['projection_batches']-(grouped+calls)*104)//4)
        draft_prompt=grouped+extra
        cache_grouped=info.get('cache_grouped',grouped_tokens+2*(cache_groups-draft_prompt))
        check(draft_prompt<=cache_groups<=draft_prompt+accepted//2 and
              2*(cache_groups-draft_prompt)<=cache_grouped-grouped_tokens<=min(accepted,depth*(cache_groups-draft_prompt)) and
              cache==info.get('cache_rows',cache),'draft KV cache rows')
        cache_blocks=cache-cache_grouped+cache_groups
        grouped+=calls
        grouped_tokens+=rows
        tokens+=proposed-accepted
    # Only neural proposals ran the draft block. Lookup proposals still
    # participate in the target rows, verifier and rollback counts above.
    proposed-=lookup
    resnorm=info.get('resnorm',False)
    check(type(resnorm) is bool and (not resnorm or
          ('ffn_add_calls' in info and info.get('tp_output') and info.get('parallel_norm'))),
          'invalid residual RMS mode')
    if 'ffn_add_calls' in info:
        short_blocks=blocks-large+predictions-1-accepted
        nadds=info['ffn_add_calls']
        check(tp_query and type(nadds) is int and nadds==64*short_blocks+proposed,
              'fused residual call count')
    for i,pd in enumerate(info['pds']):
        start,stop=(0,split) if i==0 else (split,64)
        layers=stop-start
        attn=stop//4-start//4
        gdn=layers-attn
        ffn=64 if tp else layers
        check(pd['device']==i,f'PD{i} ordering')
        if 'batch' in info:
            check(pd['projection_batches']==grouped*(attn*4+gdn*3)+i*(4-int(kv_only))*cache_groups,f'PD{i} projection batches')
            check(pd['ffn_batches']==grouped*64,f'PD{i} FFN batches')
        # Shared context reset zeroes two recurrent buffers per GDN layer.
        # One embedding op per input, three vocabulary operations per prediction.
        cl=(2*gdn+tokens*(int(i==0)+layers*4+attn*2+gdn*4+(0 if tp else layers))+
            (3*predictions if i else 0))
        if not reset:
            cl-=2*gdn
        # Batched kernels consume the complete row group in one launch.
        savings=grouped_tokens-grouped
        if info.get('batched_attention'):
            cl-=attn*savings
        if info.get('batched_state'):
            cl-=(layers*4+gdn*4)*savings
        if info.get('parallel_norm'):
            cl+=layers*(tokens-savings)+i*(cache_blocks+proposed)
        if resnorm:
            # Wide FFN prepares the next layer on the same PD
            # and one fewer projection join per wide layer.
            cl-=(2*layers-1)*large
        if info.get('rope_batch'):
            # Only groups of up to eight rows use the fused rotary kernel.
            batched=savings if batch<=8 else max(0,prompt%batch-1) if prompt%batch<=8 else 0
            cl-=attn*batched
            if i and depth:
                cl-=cache_grouped-cache_groups
        if info.get('combined_qkv',tp_query and info.get('batched_attention')):
            check(tp_query,'combined projection without TP')
            cl+=layers*grouped
        if info.get('tp_attention'):
            check(info.get('combined_qkv') and info.get('rope_batch') and info.get('batched_attention'),
                  'inconsistent split attention')
            # The implicit K/V unpack is part of RoPE on both chips. The
            # owner's batched join replaces its former batched unpack.
            cl+=2*attn*(tokens-savings)
            # Q/K rotation and attention still consume eight rows at a time
            # on each PD. Every wide output projection adds one concatenation.
            cl+=4*attn*extra+layers*large
        if info.get('tp_gdn'):
            # Two filters, delta updates and gates per layer. The paired
            # path extracts beta/alpha on both chips and joins at the owner.
            check(info.get('combined_qkv') and info.get('paired_state'),'split GDN mode')
            per=3 if info.get('packed_gdn') else 5 if info.get('gdn_pair') else 4
            cl+=gdn*(per*(tokens-savings)-grouped+2*int(reset))
            if depth:
                cl+=gdn*commits
        segments=pd.get('segments',0)
        check(type(segments) is int and segments>=0,'invalid parallel KV count')
        target=info['pds'][0].get('segments',0)
        check(target%16==0 and target<=16*(tokens-savings+extra) and
              0<=segments-target<=i*proposed and (parallel or not segments),
              'invalid parallel KV count')
        if parallel and info.get('attention_16'):
            # The long-history partition starts at position 128. Whole
            # 64/128-row blocks always run serially along the time axis.
            end=retained+info['prompt_tokens']
            start=retained+cached
            narrow=0
            for length,bulk in zip(spans,tiles_per_span):
                narrow+=sum(p>=128 for p in range(start+bulk,start+length,batch))
                start+=length
            decode=tokens-savings-blocks
            if end>=128:
                check(segments==16*(narrow+decode)+i*proposed,'parallel KV work')
            elif end+predictions-1+(depth if proposed else 0)<=128:
                check(segments==0,'unexpected early KV partition')
            else:
                check(target<=16*decode,'parallel KV boundary')
        cl+=segments
        if compressed:
            cl+=16*(tokens-savings)
        if info.get('attention_16'):
            # One fewer attention call per pair of eight-row slices.
            pairs=covered//16
            check(not pairs or info.get('tp_attention'),'wide attention layout')
            cl-=16*pairs
        q4=tokens*(gdn*3+attn*4+ffn*3)
        if info.get('shard_argmax'):
            check(info.get('tp_vocab'),'distributed argmax requires split vocabulary')
            if not i:
                cl+=predictions+proposed
        q6=0
        if info.get('tp_vocab',False):
            check(tp_query,'split vocabulary requires split query')
            # Skipped decisions consume projections only. Neither top kernel
            # runs for a second row discarded on the first mismatch or EOG.
            q4+=tiles*(predictions+wasted)
        elif i:
            if info['output_type']=='Q6_K':
                q6+=8*predictions
            else:
                q4+=8*predictions
        if depth:
            if 'journal_commits' in info:
                cl+=gdn*commits
            q4+=(3+tiles)*proposed
            if i:
                q4+=(4-int(kv_only))*cache+5*proposed
                # Initial h[-1], normalizations for every target block,
                # embeddings/hidden-state normalization and the MTP layer.
                cl+=int(reset)+blocks-1-accepted+2*(cache+proposed)
                if wide==128:
                    cl+=sum(full)  # second 64-row MTP target normalization
                cl+=cache_blocks+cache+cache_groups+9*proposed
                if fast_cache:
                    # One paired RMS per cache block or proposal, then
                    # one pair of norms and KV rotation per target block.
                    cl-=2*(cache+proposed)-(cache_blocks-extra+proposed)
                    cl-=3*extra+(cache_groups if kv_only else draft_prompt)  # skip Q/K/V unpack
            else:
                cl+=cache+proposed
                if fast_cache:
                    cl-=prompt+tail  # initial target embeddings are reused
        for name,expected in dict(cl=cl,q4=q4,q6=q6,ffn=tokens*ffn+proposed).items():
            check(pd[name]==expected,f'PD{i} {name} expected {expected}, found {pd[name]}')
    return {'input_steps':committed,'target_rows':tokens,'mtp_depth':depth,'head_predictions':predictions,
            'prompt_blocks':blocks,'multirow_blocks':grouped,'tp_query':tp_query,'verified':True}


def _same_worker(previous,row):
    settings=('model','output_type','context','batch','prefill_batch','split','mtp_depth','tp_ffn',
              'paired','tp_query','tp_compact','tp_output','tp_attention','parallel_kv','attention_16',
              'tp_gdn','matrix_owners','gdn_pair','packed_gdn','fast_prefill','mtp_cache','mtp_kv_only','adaptive_mtp',
              'kv_bf16','kv_q8','draft_kv_bf16','shared_kv','vocab_mode','tp_vocab','vocab_tiles_per_pd','shard_argmax','combined_qkv','rope_batch',
              'batched_attention','batched_state','paired_state','parallel_norm','resnorm')
    # Earlier reports may omit these counters. Their presence is stable
    # while a worker is reusing either recurrent state or a checkpoint.
    counters=('lookup_calls','lookup_direct_calls','ffn_add_calls','journal_commits','cache_rows')
    return (all(row.get(k)==previous.get(k) for k in settings) and
            all((k in row)==(k in previous) for k in counters))


def _check_commits(previous,row):
    if 'pending_updates' not in previous:
        return
    # The first prefill block commits any pending prefix. Only an ordinary
    # one-token tail after a successful speculation can add another commit.
    tail=row['output_tokens']+int(row['eog'])-1-row['verify_calls']-row['draft_accepted']
    commits=row['journal_commits']-int(previous['pending_updates']>0)
    check(0<=commits<=int(tail and row['draft_accepted']>0),
          'previous accepted rows were not committed exactly once')


def verify_sequence(records, *, allow_extended_proposals=False):
    """Also check recurrent state shared across consecutive turns."""
    previous=None
    checkpoint=0
    fixed_checkpoint=False
    checks=[]
    for row in records:
        checks.append(verify(row,allow_extended_proposals=allow_extended_proposals))
        live=row.get('continued_chat',False)
        if 'document_cache' in row:
            check(previous is None,'repeated document checkpoint transfer')
        if row.get('document_cache')=='read':
            checkpoint=row['cached_tokens']
            fixed_checkpoint=True
        elif row.get('cached_tokens'):
            check(previous and 'turn' in previous and row.get('turn')==previous['turn']+1 and
                  row['cached_tokens']==(previous.get('session_tokens') if live else checkpoint) and
                  (live or row.get('fixed_document',False)==fixed_checkpoint) and
                  _same_worker(previous,row),
                  'no matching previous prefix checkpoint')
            if live:
                check(not previous.get('chat') and
                      row['prompt_tokens']>previous['prompt_tokens']+previous['output_tokens'],
                      'live continuation did not retain the previous answer')
                _check_commits(previous,row)
        else:
            checkpoint=row.get('saved_prefix_tokens',0)
            fixed_checkpoint=row.get('fixed_document',False)
        if row.get('chat'):
            check({'turn','state_reset','session_tokens','retained_tokens'}<=row.keys(),'chat history')
            if row['state_reset']:
                check(row['turn']==1,'chat reset')
            else:
                check(previous and previous.get('chat') and previous['turn']+1==row['turn']
                      and previous['session_tokens']==row['retained_tokens']
                      and _same_worker(previous,row),'chat history')
                _check_commits(previous,row)
        previous=row
    check(checks,'empty report')
    return checks


def _unique_keys(pairs):
    fields=dict(pairs)
    check(len(fields)==len(pairs),'duplicate receipt key')
    return fields


def check_report(path):
    text=path.read_text(encoding='utf-8')
    if path.suffix=='.jsonl':
        # U+2028 and U+2029 may appear literally inside a JSON answer.
        rows=(json.loads(line,object_pairs_hook=_unique_keys) for line in text.split('\n') if line.strip())
        return verify_sequence(rows)
    return [verify(json.loads(text,object_pairs_hook=_unique_keys))]


if __name__=='__main__':
    p=ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('result',type=Path)
    args=p.parse_args()
    try:
        checks=check_report(args.result)
    except (OSError,ValueError,RecursionError) as exc:
        p.error(str(exc))
    for check_result in checks:
        print(json.dumps(check_result))
