// A physical matrix writes "width" successive elements every "pitch"
// elements. Include the gaps in its span, but allow other heads in them.
// Negative GEMV increments visit the same low-to-high slots in reverse.
struct OutputLayout {
    size_t width, pitch, span;

    bool strided_overlap(int count, size_t stride) const {
        if (count<=1 || stride>=span) return false;
        if (stride<width) return true;
        // Two outputs separated by i batches overlap iff i*stride is less
        // than span and within width-1 of a multiple of pitch. Search all
        // relevant i in logarithmic time, even for a large Lt batch count.
        size_t limit=std::min(size_t(count-1),(span-1)/stride);
        size_t period=pitch;
        while (limit) {
            const size_t r=stride%period;
            const size_t step=std::min(r,period-r);
            if (step<width) return true;
            // For i=1..limit, the only multiples j*period that can be
            // near i*step have j=1..floor((limit*step+width-1)/period).
            // Invert the search. A nearest endpoint is always in range
            // (or the last i is itself close). The period at least halves.
            // count <= INT_MAX and pitch <= INT_MAX+1 in element units.
            limit=(limit*step+width-1)/period;
            stride=period;
            period=step;
        }
        return false;
    }

    // Pointer arrays need not be sorted, evenly spaced, or disjoint in
    // their padding. The caller has already excluded duplicate starts.
    bool array_overlap(const std::map<uintptr_t,uintptr_t> &outputs,size_t bytes) const {
        if (outputs.size()<2) return false;
        auto conflict=std::adjacent_find(outputs.begin(),outputs.end(),
            [](const auto &a,const auto &b){return b.first<a.second;});
        if (conflict==outputs.end()) return false;
        if (width==pitch) return true;
        auto oldest=outputs.begin();
        std::set<uintptr_t> starts;
        for (const auto &[base,end]:outputs) {
            // Keep only earlier outputs whose full spans intersect this one.
            while (oldest->second<=base) {
                starts.erase((oldest->first/bytes)%pitch);
                ++oldest;
            }
            const auto lane=(base/bytes)%pitch;
            if (!starts.empty()) {
                // Equal pitches reduce the remaining test to circular
                // distances to the clockwise and counterclockwise neighbors.
                const auto it=starts.lower_bound(lane);
                const size_t right=it==starts.end() ? *starts.begin()+pitch : *it;
                const size_t left=it==starts.begin() ? *starts.rbegin() : *std::prev(it)+pitch;
                if (right-lane<width || lane+pitch-left<width) return true;
            }
            starts.emplace(lane);
        }
        return false;
    }
};
