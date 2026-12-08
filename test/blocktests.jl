module LazyArraysBlockArraysTest
using LazyArrays, ArrayLayouts, BlockArrays, FillArrays, Test
using LazyArrays: LazyArrayStyle, PaddedLayout, PaddedColumns, PaddedRows, paddeddata, ApplyLayout, CachedArray, arguments
using ..InfiniteArrays: OneToInf
using BlockArrays: blockcolsupport, blockrowsupport, blockvec
using LinearAlgebra: Diagonal
const BlockVec{T, M<:AbstractMatrix{T}} = ApplyVector{T, typeof(blockvec), <:Tuple{M}}

struct TestLazyStyle{N} <: LazyArrays.AbstractLazyArrayStyle{N} end

# a concatenation with blocked axes that is not a BlockedArray
struct BlockedConcat{T,N,AA<:AbstractArray{T,N},Ax} <: AbstractArray{T,N}
    A::AA
    axes::Ax
end
Base.size(B::BlockedConcat) = size(B.A)
Base.axes(B::BlockedConcat) = B.axes
Base.getindex(B::BlockedConcat{T,N}, k::Vararg{Int,N}) where {T,N} = B.A[k...]
ArrayLayouts.MemoryLayout(::Type{<:BlockedConcat{T,N,AA}}) where {T,N,AA} = MemoryLayout(AA)
LazyArrays.arguments(lay::ApplyLayout{typeof(vcat)}, B::BlockedConcat) = arguments(lay, B.A)
LazyArrays.arguments(lay::ApplyLayout{typeof(hcat)}, B::BlockedConcat) = arguments(lay, B.A)

@testset "Lazy BlockArrays" begin
    @testset "LazyBlock" begin
        @test Block(5) in BroadcastVector(Block, [1,3,5])
        @test Base.broadcasted(LazyArrayStyle{1}(), Block, 1:5) ≡ Block.(1:5)
        @test Base.broadcasted(LazyArrayStyle{1}(), Int, Block.(1:5)) ≡ 1:5
        @test Base.broadcasted(LazyArrayStyle{0}(), Int, Block(1)) ≡ 1
        @test BlockArrays._broadcaststyle(TestLazyStyle{1}()) isa TestLazyStyle{1}
        @test Base.broadcasted(TestLazyStyle{1}(), Block, 1:5) ≡ Block.(1:5)
        @test Base.broadcasted(TestLazyStyle{1}(), Int, Block.(1:5)) ≡ 1:5
        @test Base.broadcasted(TestLazyStyle{0}(), Int, Block(1)) ≡ 1

        b = BlockedVector(randn(5), [2,3])
        @test Base.BroadcastStyle(TestLazyStyle{1}(), Base.BroadcastStyle(typeof(b))) == LazyArrayStyle{1}()

        @testset "different dimensions" begin
            B = BlockedMatrix(randn(5,5), [2,3], [2,3])
            @test Base.BroadcastStyle(TestLazyStyle{2}(), Base.BroadcastStyle(typeof(b))) == LazyArrayStyle{2}()
            @test Base.BroadcastStyle(TestLazyStyle{1}(), Base.BroadcastStyle(typeof(B))) == LazyArrayStyle{2}()

            # previously the styles conflicted, so these were materialized, which never finishes for infinite arrays
            A = BroadcastMatrix(exp, randn(5,5))
            @test Base.Broadcast.combine_styles(b, A) == Base.Broadcast.combine_styles(A, b) == LazyArrayStyle{2}()
            @test b .* A isa BroadcastMatrix
            @test b .* A == Vector(b) .* Matrix(A)
            # LinearAlgebra implements this as broadcast(*, b, A, permutedims(b))
            @test Diagonal(b) * A * Diagonal(b) isa BroadcastMatrix
            @test Diagonal(b) * A * Diagonal(b) ≈ Diagonal(Vector(b)) * Matrix(A) * Diagonal(Vector(b))
        end
    end

    @testset "LazyBlockArray Triangle Recurrences" begin
        N = 1000
        n = mortar(BroadcastArray(Fill,Base.OneTo(N),Base.OneTo(N)))
        k = mortar(BroadcastArray(Base.OneTo,Base.OneTo(N)))

        @test view(n, Block(5)) ≡ Fill(5,5)
        @test view(k,Block(5)) ≡ Base.OneTo(5)
        a = b = c = 0.0
        # for some reason the following was causing major slowdown. I think it
        # went pass a limit to Base.Broadcast.flatten which caused `bc.f` to have a strange type.
        # bc = Base.Broadcast.instantiate(Base.broadcasted(/, Base.broadcasted(*, k, Base.broadcasted(-, Base.broadcasted(-, k, n), a)), Base.broadcasted(+, 2k, b+c-1)))

        bc = Base.Broadcast.instantiate(Base.broadcasted((k,n,a,b,c) -> k * (k-n-a) / (2k+(b+c-1)), k, n, a, b, c))
        @test axes(n,1) ≡ axes(k,1) ≡ axes(bc)[1] ≡ blockedrange(Base.OneTo(N))
        u = (k .* (k .- n .- a) ./ (2k .+ (b+c-1)))
        @test u == (Vector(k) .* (Vector(k) .- Vector(n) .- a) ./ (2Vector(k) .+ (b+c-1)))
        @test copyto!(u, bc) == (k .* (k .- n .- a) ./ (2k .+ (b+c-1)))
        @test @allocated(copyto!(u, bc)) ≤ 1000
        # not clear why allocatinos so high: all allocations are coming from checking
        # axes

        u = BlockedArray{Float64}(undef, collect(1:N))
        @test copyto!(u, bc) == (k .* (k .- n .- a) ./ (2k .+ (b+c-1)))
        @test @allocated(copyto!(u, bc)) ≤ 1000
    end

    @testset "padded" begin
        c = Vcat(randn(3), Zeros(7))
        b = BlockedVector(c, 1:4)
        @test MemoryLayout(b) isa PaddedColumns
        @test b[Block.(2:3)] isa BlockedVector{Float64,<:ApplyArray}
        @test MemoryLayout(b[Block.(2:3)]) isa PaddedColumns
        @test b[Block.(2:3)] == b[2:6] 
        
        c = BlockedVector(Vcat(1, Zeros(5)), 1:3)
        @test paddeddata(c) == [1]
        @test paddeddata(c) isa BlockedVector
        @test blockcolsupport(c) == Block.(1:1)
        C = BlockedArray(Vcat(randn(2,3), Zeros(4,3)), 1:3, [1,2])
        @test blockcolsupport(C) == Block.(1:2)
        @test blockrowsupport(C) == Block.(1:2)
        
        @test C[Block.(1:2),1:3] == C[Block.(1:2),Block.(1:2)] == C[1:3,Block.(1:2)] == C[1:3,1:3]
        
        H = BlockedArray(Hcat(1, Zeros(1,5)), [1], 1:3)
        @test MemoryLayout(H) isa PaddedRows
        @test paddeddata(H) == Ones(1,1)
        
        c = cache(Zeros(55));
        c[2] = 3;
        b = BlockedArray(c,1:10);
        @test paddeddata(b) == [0;3;0]

        b[10] = 5;
        @test MemoryLayout(b) isa PaddedColumns{DenseColumnMajor}
        @test paddeddata(b) isa BlockedVector
        @test paddeddata(b) == [0; 3; zeros(7); 5]

        @test LazyArrays.resizedata!(b, 20) === b;
        @test length(paddeddata(b)) == 21
        
        @test paddeddata(BlockedArray(Vcat(2, Zeros{Int}(3)), [2,2])) == [2,0]
    end

    @testset "Lazy block" begin
        b = BlockedVector(randn(5),[2,3])
        c = BroadcastVector(exp,1:5)
        @test c .* b isa BroadcastVector
        @test b .* c isa BroadcastVector
        @test (c .* b)[Block(1)] == c[1:2] .* b[Block(1)]

        @test LazyArrays.call(BlockedVector(c, [2,3])) == exp

        b = BlockedVector(randn(5),[2,3])
        a = ApplyArray(+, b, b)

        @test exp.(view(a,Block.(1:2))) == exp.(a)

        B = BlockedMatrix(randn(5,3),[2,3],[1,2])
        A = ApplyArray(+, B, B)
        @test exp.(view(A, Block.(1:2), Block.(1:2))) == exp.(view(A, 1:5, Block.(1:2))) == exp.(view(A, Block.(1:2), 1:3)) == exp.(A)

        C = BlockedMatrix(randn(3,2),[1,2],[1,1])
        M = ApplyArray(*, B, C)
        @test M[Block.(1:2),Block.(1:2)] == B*C
    end

    @testset "PaddedArray" begin
        p = PaddedArray(1:5, (blockedrange(1:4),))
        @test paddeddata(p) == [1:5; 0]
        @test blocksize(paddeddata(p),1) == 3
    end

    @testset "broadcaststyle" begin
        r = blockedrange(Vcat(1,4:5))
        @test Base.BroadcastStyle(typeof(r)) isa LazyArrayStyle{1}
    end

    @testset "Cached Block Matrix" begin
        C = cache(BlockedArray(Vcat([1 2 3; 4 5 6], Ones(4,3)), 1:3, [1,2]))
        @test C[Block(2,2)] == C[2:3,Block(2)] ==  C[Block(2),2:3] == C[Block(2),Block(2)] == [5 6; 1 1]
        @test C[Block.(1:2), Block.(1:2)] == C[1:3,1:3]
        @test C[Block(2),2] == [5,1]
        @test C[:,Block(2)] == C[Block.(1:3),Block(2)]
        @test C[Block(2),:] == C[Block(2), Block.(1:2)]
    end

    @testset "Cached array with blocked axes" begin
        for c in (CachedArray([1.,2,3,4,5], Zeros((blockedrange(1:4),))),
                  CachedArray([1.,2,3], BlockedVector(collect(1.0:10), 1:4)))
            b = BlockedVector(Vector(c), 1:4)
            @test c[Block(3)] == b[Block(3)]
            @test c[Block(2)[2]] == b[Block(2)[2]]
            @test c[Block(3)[1:2]] == b[Block(3)[1:2]]
            @test view(c, Block(3)) == b[Block(3)]
            @test c[Block.(1:4)] == b
            @test c[Block.(2:3)] isa BlockedVector
            @test c[Block.(2:3)] == b[Block.(2:3)]
            @test blockisequal(axes(c[Block.(2:3)]), axes(b[Block.(2:3)]))
            @test c[[Block(3),Block(1)]] == b[[Block(3),Block(1)]]
        end

        c = CachedArray([1.,2,3,4,5], Zeros((BlockedOneTo(ArrayLayouts.RangeCumsum(OneToInf())),)))
        @test c[Block(3)] == view(c, Block(3)) == [4,5,0]
        @test c[Block(2)[2]] == 3
        @test c[Block(3)[2:3]] == [5,0]
        @test c[Block.(1:20)] isa BlockedVector
        @test blocklengths(axes(c[Block.(1:20)],1)) == 1:20
        @test c[Block.(1:20)] == [1:5; zeros(205)]

        C = CachedArray(reshape(collect(1.0:6),2,3), Zeros((blockedrange(1:3), blockedrange([2,2]))))
        B = BlockedMatrix(Matrix(C), 1:3, [2,2])
        @test C[Block(1),Block(2)] == C[Block(1,2)] == B[Block(1,2)]
        @test C[Block.(1:2),Block.(1:2)] == B[Block.(1:2),Block.(1:2)]
        @test C[Block(2)[1],Block(1)[2]] == C[BlockIndex((2,1),(1,2))] == B[Block(2)[1],Block(1)[2]]
        @test C[Block(2,1)[1:2,2:2]] == B[Block(2,1)[1:2,2:2]]
    end

    @testset "subpadded" begin
        c = BlockedVector(Vcat(1, Zeros(5)), (Base.OneTo(6),))
        @test paddeddata(view(c, Base.OneTo(3))) == [1,0,0]
    end

    @testset "arguments vcat" begin
        a = BlockedArray(Vcat([1, 2, 3], Ones(3), [4,4]), [3,3,2])
        @test ApplyArray(view(a, Block.(1:2))) == [1:3; Ones(3)]
        @test ApplyArray(view(a, Block.(2:3))) == [Ones(3); 4; 4]
        
        # blocks need not match the arguments of the vcat
        a = BlockedArray(Vcat([1, 2, 3], Ones(3)), 1:3)
        @test ApplyArray(view(a, Block.(1:2))) == 1:3
        @test a[Block.(1:2)] == 1:3
        @test blocklengths(axes(a[Block.(2:3)], 1)) == 2:3
        @test a[Block.(2:3)] == [2; 3; Ones(3)]

        v = BlockedVector(Vcat([2.0], 1.0:9), [2, 8])
        @test v[Block.(1:1)] == [2.0, 1.0]
        @test v[Block.(1:2)] == Vector(v)

        # scalar arguments
        for v in (BlockedVector(Vcat(2.0, 1.0:9), [1, 9]), BlockedVector(Vcat(2.0, 3.0, 1.0:9), [1, 3, 3, 4]),
                  BlockedVector(Vcat(2.0, BlockedVector(collect(1.0:9), [2,3,4])), [1,2,3,4]))
            for KR in (Block.(1:1), Block.(1:2), Block.(2:blocklength(v)), Block.(1:blocklength(v)))
                @test v[KR] == Vector(v)[axes(v,1)[KR]]
                @test blocklengths(axes(v[KR], 1)) == blocklengths(axes(v,1))[Int.(KR)]
                @test ApplyArray(view(v, KR)) == Vector(v)[axes(v,1)[KR]]
            end
            R = BlockedMatrix(transpose(v.blocks), [1], blocklengths(axes(v,1)))
            @test R[Block.(1:1), Block.(1:2)] == Matrix(R)[1:1, axes(v,1)[Block.(1:2)]]
            @test blocklengths.(axes(R[Block.(1:1), Block.(1:2)])) == ([1], blocklengths(axes(v,1))[1:2])
        end

        # rows of a vcat in a single block
        A = BlockedMatrix(Vcat(transpose(Vcat(2.0, 1.0:9)), transpose(Vcat(3.0, 1.0:9))), [2], Fill(1, 10))
        @test A[Block.(1:1), Block.(1:3)] == Matrix(A)[:, 1:3]
        @test blocklengths.(axes(A[Block.(1:1), Block.(1:3)])) == ([2], [1, 1, 1])

        a = BlockedArray(Vcat(blockedrange(1:3), blockedrange(1:2)), [1:3; 1:2])
        @test ApplyArray(view(a, Block.(1:2))) == 1:3
        @test ApplyArray(view(a, Block.(2:4))) == [2:6; 1]

        A = BlockedArray(Vcat([1 2 3; 4 5 6], Ones(3,3), fill(4, 2, 3)), [2,3,2], [3])
        @test ApplyArray(view(A, Block.(1:2), Block(1))) == [[1 2 3; 4 5 6]; ones(3,3)]
        @test ApplyArray(view(A, Block(1), Block(1))) == [1 2 3; 4 5 6]

        B = BlockedArray(Vcat([1 2 3; 4 5 6], Ones(3,3), fill(4, 2, 3))', [3], [2,3,2])
        @test ApplyArray(view(B, Block.(1:1), Block(1))) == [1 4; 2 5; 3 6]

        # blocked rows, unblocked columns
        A = BlockedArray(Vcat(transpose(Vcat(2.0, 1.0:3)), transpose(Vcat(3.0, 1.0:3)), ones(2,4)), (blockedrange([1,3]), Base.OneTo(4)))
        @test A[Block.(1:1), Block(1)] == [2 1 2 3]
        @test A[Block.(1:2), Block(1)] == Matrix(A)
        @test blocklengths(axes(A[Block.(1:2), Block(1)], 1)) == [1, 3]
    end

    @testset "block-indexing a BlockedArray wrapping a broadcast" begin
        v = BlockedVector(BroadcastVector(*, 2, 1.0:10), [1,2,3,4])
        w = BlockedVector(2 .* collect(1.0:10), [1,2,3,4])
        for KR in (Block.(1:3), Block.(2:3), Block(2), Block(2)[1:2], 2:5)
            @test v[KR] == w[KR]
            @test blockisequal(axes(v[KR]), axes(w[KR]))
        end
        @test v'[:, Block.(1:3)] == w'[:, Block.(1:3)]
        @test blockisequal(axes(v'[:, Block.(1:3)]), axes(w'[:, Block.(1:3)]))

        A = BlockedMatrix(BroadcastMatrix(+, reshape(1.0:30, 6, 5), 1), [1,2,3], [2,3])
        B = BlockedMatrix(Matrix(A), [1,2,3], [2,3])
        for (KR, JR) in ((Block.(1:2), Block.(1:2)), (Block.(1:2), :), (:, Block.(2:2)), (Block.(1:2), 1:3),
                         (Block.(1:2), Block(1)), (Block.(1:2), 2), (Block(2), Block.(1:2)))
            @test A[KR, JR] == B[KR, JR]
            @test blockisequal(axes(A[KR, JR]), axes(B[KR, JR]))
        end
    end

    @testset "arguments of concatenation with blocked axes" begin
        a = BlockedConcat(Vcat([0], BlockedVector(1:3, [1,2]), BlockedVector(4:6, [2,1])), (blockedrange([1,1,2,2,1]),))
        for KR in (Block.(1:1), Block.(2:3), Block.(1:5), Block.(3:4), Block.(4:5), Block.(5:5), Block.(2:1))
            @test vcat(arguments(view(a, KR))...) == Vector(a)[axes(a,1)[KR]]
        end

        A = BlockedConcat(Vcat(BlockedMatrix([0 0 0], [1], [1,2]), BlockedMatrix(ones(3,3), [1,2], [1,2]), BlockedMatrix(fill(2,3,3), [2,1], [1,2])),
                          (blockedrange([1,1,2,2,1]), blockedrange([1,2])))
        for KR in (Block.(1:1), Block.(2:3), Block.(1:5), Block.(3:4), Block.(5:5)), J in (Block(1), Block(2))
            @test vcat(arguments(view(A, KR, J))...) == Matrix(A)[axes(A,1)[KR], axes(A,2)[J]]
        end

        H = BlockedConcat(Hcat(BlockedMatrix([0; 0; 0;;], [1,2], [1]), BlockedMatrix(ones(3,3), [1,2], [1,2]), BlockedMatrix(fill(2,3,3), [1,2], [2,1])),
                          (blockedrange([1,2]), blockedrange([1,1,2,2,1])))
        for K in (Block(1), Block(2)), JR in (Block.(1:1), Block.(2:3), Block.(1:5), Block.(3:4), Block.(5:5))
            @test hcat(arguments(view(H, K, JR))...) == Matrix(H)[axes(H,1)[K], axes(H,2)[JR]]
        end
        for KR in (Block.(1:1), Block.(1:2)), J in (Block(1), Block(3), Block(5))
            @test hcat(arguments(view(H, KR, J))...) == Matrix(H)[axes(H,1)[KR], axes(H,2)[J]]
        end
    end

    @testset "BlockVec" begin
        X = randn(5,4)
        b = BlockVec(X)
        @test size(b) == (20,)
        @test length(b) == 20
        @test MemoryLayout(b) isa ApplyLayout{typeof(blockvec)}
        @test b == vec(X)
        @test view(b, Block(3)) ≡ view(X, :, 3)
        @test b[Block(3)] isa Vector
        b[5] = 6
        @test X[5] == 6
        @test resize!(b, Block(2)) == b[Block.(1:2)]

        c = BlockVec(X')
        @test c == vec(X')
        @test view(c, Block(3)) ≡ view(X', :, 3)
        @test resize!(c, Block(2)) == c[Block.(1:2)]

        c = BlockVec(transpose(X))
        @test c == vec(transpose(X))
        @test view(c, Block(3)) ≡ view(transpose(X), :, 3)
        @test resize!(c, Block(2)) == c[Block.(1:2)]

        X = cache(Zeros(5,6));
        X[1,1] = 2
        c = BlockVec(X);
        @test MemoryLayout(c) isa PaddedColumns
        @test paddeddata(c) isa BlockVec
        @test paddeddata(c) == [2]

        a = ApplyArray(blockvec, (1:5)')
        b = BlockedArray(Vcat([1,2], Zeros(3)), (axes(a,1),))
        
        @test a + b == b + a
        @test a - b == -(b-a)
        @test a + a == 2a
        @test b + b == 2b
    end

    @testset "BlockHcat" begin
        H = BlockedArray(Hcat(randn(2,2), randn(2,3)), [1,1], [2,3]) 
        @test H == H[1:2,:] == H[1:2,Block.(1:2)]
        V = view(H,1:2,Block.(1:2))
        @test rowsupport(V)  == 1:5
    end

    @testset "sortedunion vcat" begin
        A = Vcat(1, 3:10)
        B = Vcat(2, 4:10)
        @test BlockArrays.sortedunion(A, 4:12) ≡ BlockArrays.sortedunion(4:12, A) ≡ Vcat(1,3:12)
        @test BlockArrays.sortedunion(A, 1:12) ≡ BlockArrays.sortedunion(1:12, A) ≡ 1:12
        @test BlockArrays.sortedunion(A, B) ≡ BlockArrays.sortedunion(B, A) ≡ Vcat(1, 2, 3:10)
        @test BlockArrays.sortedunion(A, A) ≡ A
        # c ∈ r branch: c=4 is inside sortedunion(3:10, 6:10)=3:10
        @test BlockArrays.sortedunion(A, Vcat(4, 6:10)) ≡ Vcat(1, 3:10)
        # AbstractVector (non-range) dispatch
        C = Vcat(1, collect(3:10))
        D = Vcat(2, collect(4:10))
        @test BlockArrays.sortedunion(C, D) == Vcat(1, 2, collect(3:10))
    end
end
end