// Only locally compiled, remapped shaders are used in the numeric test.
// All deliberately invalid variants stop at plan creation.
namespace portable_import {
using Words = std::vector<uint32_t>;

size_t find_op(const Words &code, uint32_t op) {
    for (size_t i = 5; i < code.size(); i += code[i] >> 16) {
        const size_t n = code[i] >> 16;
        require(n && n <= code.size()-i, "truncated portable fixture");
        if ((code[i] & 0xffff) == op) return i;
    }
    throw std::runtime_error("missing portable fixture instruction " + std::to_string(op));
}

void adapt(Words &code) {
    const size_t entry = find_op(code,15);
    require(code[entry+2] > 0 && code[3] > 346, "missing sparse IDs");
    code[2] ^= 1u;
    code[3] += 101;
    const size_t name = find_op(code,5);
    require((code[name] >> 16) == 4, "expected main debug name");
    static constexpr char text[8] = u8"입력";
    std::memcpy(&code[name+2],text,sizeof(text));
    std::vector<size_t> locations;
    for (size_t i = 5; i < code.size(); i += code[i] >> 16)
        if (code[i] == ((4u << 16) | 71) && (code[i+2] == 33 || code[i+2] == 34))
            locations.push_back(i);
    require(locations.size() == 6 || locations.size() == 8, "expected descriptor decorations");
    // Reorder the complete annotation instructions, with their target IDs.
    for (size_t i = 0, j = locations.size()-1; i < j; ++i,--j)
        std::swap_ranges(code.begin()+locations[i],code.begin()+locations[i]+4,
                         code.begin()+locations[j]);
}

void audit(const Kl1VkShaderStep steps[2], const Words &original) {
    uint32_t rejected = 0;
    auto check = [&](const Words &code, bool accept = false) {
        Kl1VkShaderStep copy[]{steps[0],steps[1]};
        copy[0].spirv = code.data();
        copy[0].bytes = code.size()*4;
        Kl1VkPlan *plan = nullptr;
        int rc = kl1_vk_plan_create_spirv(0,4,2,copy,&plan);
        const bool created = plan != nullptr;
        kl1_vk_plan_destroy(plan);
        require(accept ? rc == KL1_VK_SUCCESS && created : rc == KL1_VK_UNSUPPORTED_SHADER && !created,
                "portable module classification failed");
        rejected += !accept;
    };
    check(original,true);
    auto change = [&](size_t index, uint32_t value) {
        auto code = original;
        code[index] = value;
        check(code);
    };
    // All word-aligned truncations, including truncated embedded GLSL.
    for (size_t n = 0; n < original.size(); ++n)
        check(Words(original.begin(),original.begin()+n));
    change(0,0); change(1,0x10200); change(3,0); change(3,0x400001); change(4,1);
    const size_t entry = find_op(original,15), mode = find_op(original,16);
    const size_t source = find_op(original,3), file = find_op(original,7);
    const size_t name = find_op(original,5), member = find_op(original,6);
    const size_t line = find_op(original,8), function = find_op(original,54);
    const uint32_t main_id = original[entry+2], interface_id = original[entry+5];
    const size_t instr = find_op(original,12);
    require((original[instr] >> 16) == 8 && original[instr+4] == 50, "expected Fma");
    change(instr+4,49); change(instr+5,original[instr+6]); // ext opcode and operand
    change(entry+1,4); change(entry+3,0); change(entry+2,0);
    change(mode+1,original[3]); change(mode+1,interface_id); change(mode+3,8);
    change(find_op(original,43)+3,123); // literal (never remapped)
    change(find_op(original,32)+2,123); // storage class
    change(find_op(original,23)+3,4);   // vector component count
    change(find_op(original,72)+4,8);   // member offset
    change(find_op(original,246)+3,1);   // loop control
    change(file+1,0); change(source+3,main_id); change(line+1,main_id);
    change(line,(3u<<16)|8); change(file,0); change(source,UINT32_MAX);
    change(name+1,original[3]-1); change(member+1,main_id); change(member+2,100);
    change(name+2,0x008080c0); change(name+2,0x00a080ed); // malformed UTF-8
    change(name+2,0); change(name+3,0x41780000); // trailing data
    change(source+(original[source]>>16)-1,0x68686868); // missing terminator
    auto code = original;
    code[entry+2] = code[mode+1] = code[function+2] = code[name+1] = interface_id;
    check(code); // a consistent many-to-one mapping is still forbidden
    code = original;
    for (size_t i = 5; i < code.size(); i += code[i] >> 16)
        if ((code[i] & 0xffff) == 8) code[i+1] = main_id;
    code[file+1] = code[source+3] = main_id;
    check(code); // file ID aliases a semantic ID
    code = original;
    code.insert(code.begin()+file,{(3u<<16)|7,original[file+1],0});
    check(code); // duplicate file
    code = original;
    code.insert(code.begin()+name,{(2u<<16)|2,0,(2u<<16)|4,0});
    check(code,true); // empty SourceContinued and SourceExtension
    code = original;
    code.insert(code.begin()+function,{(3u<<16)|5,main_id,0});
    check(code); // late debug identification
    code = original;
    code.insert(code.end(),{(4u<<16)|8,original[file+1],1,1});
    check(code); // trailing line
    size_t binding = 0, other = 0;
    for (size_t i = 5; i < original.size(); i += original[i] >> 16) {
        if (original[i] != ((4u<<16)|71) || original[i+2] != 33) continue;
        if (!binding) binding = i;
        else other = i;
    }
    require(binding && other,"two descriptors required");
    change(binding+3,original[other+3]); // conflicting location
    change(binding+1,original[other+1]); // duplicate target
    change(binding+1,interface_id);      // missing target
    change(binding+2,34);                // duplicate set
    code = original;
    code.erase(code.begin()+binding,code.begin()+binding+4);
    check(code);
    code = original;
    code.insert(code.begin()+binding,original.begin()+binding,original.begin()+binding+4);
    check(code);
    std::printf("SPIR-V debug + remapped IDs bound=%u, UTF-8, reordered locations, %u invalid modules rejected\n",
                original[3],rejected);
}
} // namespace portable_import
