// Writes an indirect argument buffer and count for the synthetic Metal test.
RWByteAddressBuffer data : register(u0, space0);

[numthreads(1, 1, 1)]
void main()
{
    data.Store3(0, uint3(3, 1, 1));
    data.Store3(16, uint3(70000, 70000, 1));
    data.Store3(32, uint3(2, 2, 1));
    data.Store3(48, uint3(5, 1, 1));
    data.Store(0x100, data.Load(0x300));
    data.Store(0x200, 0);
}
