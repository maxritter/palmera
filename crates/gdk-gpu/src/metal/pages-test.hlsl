// The title-memory page table as translated shaders read it (src/metal/tests.rs;
// gdk_shader::emit, "Title memory"): thread i reads the dword at title
// address (ud.y:ud.x) + 4i through the page table and writes it plus one at
// (ud.w:ud.z) + 4i through the UAV of that page's pair, or 0xdead where its
// read missed (the read still goes through the null view, as theirs do).
// Built with no root signature: the test gives it ours.
cbuffer UserData : register(b0, space0) { uint4 ud; };
ByteAddressBuffer page_table : register(t0, space2);

uint2 entry_of(uint lo, uint hi)
{
    bool inside = hi < 256;
    uint l1 = inside ? (hi << 4) | (lo >> 28) : 0;
    uint block = inside ? page_table.Load(l1 * 4) : 0;
    uint entry = (block << 12) | ((lo >> 16) & 0xfff);
    return page_table.Load2(4096 * 4 + entry * 8);
}

[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID)
{
    uint null_view = page_table.Load(4096 * 4);
    uint lo = ud.x + i * 4;
    uint2 from = entry_of(lo, ud.y);
    ByteAddressBuffer source = ResourceDescriptorHeap[from.x];
    uint v = source.Load(lo - from.y);
    uint out_lo = ud.z + i * 4;
    uint2 to = entry_of(out_lo, ud.w);
    RWByteAddressBuffer target = ResourceDescriptorHeap[to.x + 1];
    target.Store(out_lo - to.y, from.x == null_view ? 0xdead : v + 1);
}
