# x86-64 AVX2 smoothing and threshold scan, SysV ABI, Intel syntax.

# bab_scan(rdi acc: *const u16, rsi n, edx w1, ecx w2, r8d theta, r9 out: *mut u32) -> rax count
# s[i] = acc[i] + (acc[i-1]+acc[i+1])*w1>>16 + (acc[i-2]+acc[i+2])*w2>>16, saturating.
# Emits s[i] << 16 | i for each s[i] > theta. Reads acc[-2 .. n+17]; n <= 65536.
    .globl bab_scan
    .p2align 5
bab_scan:
    push    rbx
    vmovd   xmm5, edx
    vpbroadcastw ymm5, xmm5
    vmovd   xmm6, ecx
    vpbroadcastw ymm6, xmm6
    vmovd   xmm7, r8d
    vpbroadcastw ymm7, xmm7
    vpxor   xmm8, xmm8, xmm8
    mov     r10, r9
    xor     eax, eax
    test    rsi, rsi
    jz      4f
    .p2align 5
1:
    vmovdqu ymm1, ymmword ptr [rdi + 2*rax - 2]
    vpaddusw ymm1, ymm1, ymmword ptr [rdi + 2*rax + 2]
    vmovdqu ymm2, ymmword ptr [rdi + 2*rax - 4]
    vpaddusw ymm2, ymm2, ymmword ptr [rdi + 2*rax + 4]
    vpmulhuw ymm1, ymm1, ymm5
    vpmulhuw ymm2, ymm2, ymm6
    vpaddusw ymm1, ymm1, ymm2
    vpaddusw ymm0, ymm1, ymmword ptr [rdi + 2*rax]
    # Unsigned s > theta is (s -sat theta) != 0.
    vpsubusw ymm1, ymm0, ymm7
    vpcmpeqw ymm1, ymm1, ymm8
    vpmovmskb ecx, ymm1
    not     ecx
    test    ecx, ecx
    jnz     3f
2:
    add     rax, 16
    cmp     rax, rsi
    jb      1b
4:
    mov     rax, r9
    sub     rax, r10
    shr     rax, 2
    vzeroupper
    pop     rbx
    ret
3:
    vmovdqu ymmword ptr [rsp - 40], ymm0
    and     ecx, 0x55555555
5:
    tzcnt   edx, ecx
    movzx   ebx, word ptr [rsp - 40 + rdx]
    shr     edx, 1
    add     edx, eax
    cmp     rdx, rsi
    jae     2b
    shl     ebx, 16
    or      ebx, edx
    mov     dword ptr [r9], ebx
    add     r9, 4
    blsr    ecx, ecx
    jnz     5b
    jmp     2b
