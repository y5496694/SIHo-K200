#pragma once
#include <algorithm>
#include <vector>
#include <stdexcept>

// Only retain token IDs from the currently accepted request or live chat.
// A lookup supplies candidates, never logits or decisions.
struct PromptLookup {
    std::vector<int> ids;
    int calls=0,offered=0,hits=0,min_match=7;
    int cautious_until=0;
    int direct_calls=0,direct_offered=0,direct_hits=0;
    void begin(const int *prompt,int count,int retained) {
        if(retained<0 || retained>int(ids.size()) || count<1)
            throw std::logic_error("invalid prompt history");
        // A truncated answer can have an extra sampled but unstepped ID.
        // The native chat wrapper has placed that ID in the next input.
        ids.resize(retained);
        ids.insert(ids.end(),prompt,prompt+count);
        calls=offered=hits=0;
        cautious_until=direct_calls=direct_offered=direct_hits=0;
    }
    // If the accepted suffix has a long unambiguous match, the target
    // can check the continuation directly. Never read beyond the accepted
    // IDs, including at the end of a repeating passage.
    int continuation(int *out,int capacity) const {
        constexpr int minimum=16,limit=64;
        const int n=int(ids.size());
        if(capacity<2 || n<minimum+capacity || n<cautious_until)return 0;
        int best=minimum-1,source=-1;
        bool conflict=false;
        for(int end=n-capacity;end>=best;--end){
            if(ids[end-1]!=ids[n-1])continue;
            int length=1;
            while(length<limit && length<end && ids[end-1-length]==ids[n-1-length])++length;
            if(length>best){
                best=length;
                source=end;
                conflict=false;
            }else if(length==best && source>=0 &&
                     !std::equal(ids.begin()+end,ids.begin()+end+capacity,ids.begin()+source)){
                conflict=true;
            }
        }
        if(source<0 || conflict)return 0;
        std::copy_n(ids.begin()+source,capacity,out);
        return capacity;
    }
    // A partial match can mean the user is editing repetitive text.
    // Require more evidence for the next 96 tokens after a rejected copy.
    void record(int proposed,int accepted,bool direct=false) {
        if(proposed<1 || accepted<0 || accepted>proposed)
            throw std::logic_error("invalid lookup result");
        if(direct){
            ++direct_calls;
            direct_offered+=proposed;
            direct_hits+=accepted;
        }
        ++calls;
        offered+=proposed;
        hits+=accepted;
        if(accepted<proposed)cautious_until=int(ids.size())+96;
    }
    int extend(int first,int *out,int capacity) const {
        const int size=int(ids.size());
        if(capacity<=0 || size<min_match)return 0;
        // Compare the history suffix and one MTP prediction with earlier
        // text. Prefer the most recent among equally long matches.
        int best=(size<cautious_until?18:min_match)-1,source=-1;
        for(int j=size-2;j>=best;--j){
            if(ids[j]!=first)continue;
            int matched=1;
            while(matched<32 && matched<=j && ids[j-matched]==ids[size-matched])
                ++matched;
            if(matched>best){
                best=matched;
                source=j+1;
                if(best==32)break;
            }
        }
        if(source<0)return 0;
        const int n=std::min(capacity,size-source);
        std::copy_n(ids.begin()+source,n,out);
        return n;
    }
};
