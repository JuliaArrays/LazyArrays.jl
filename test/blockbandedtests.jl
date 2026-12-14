module LazyArraysBlockBandedMatricesTest

using LazyArrays, BlockBandedMatrices, BlockArrays, Test
using LinearAlgebra
using ArrayLayouts
using BandedMatrices
using Infinities
using ..InfiniteArrays: OneToInf
import BlockArrays: blockcolsupport, blockrowsupport
import LazyArrays: arguments, colsupport, rowsupport, resizedata!, paddeddata, islazy, LazyLayout,
                    PaddedLayout, PaddedColumns, paddeddata, ApplyLayout, LazyArrayStyle, BroadcastLayout,
                    simplifiable
import BlockBandedMatrices: _BandedBlockBandedMatrix, BandedBlockBandedColumns, BandedBlockBandedRows

LazyArraysBlockArraysExt = Base.get_extension(LazyArrays, :LazyArraysBlockArraysExt)
LazyArraysBlockBandedMatricesExt = Base.get_extension(LazyArrays, :LazyArraysBlockBandedMatricesExt)
ApplyBlockBandedLayout = LazyArraysBlockBandedMatricesExt.ApplyBlockBandedLayout
ApplyBandedBlockBandedLayout = LazyArraysBlockBandedMatricesExt.ApplyBandedBlockBandedLayout
BroadcastBlockBandedLayout = LazyArraysBlockBandedMatricesExt.BroadcastBlockBandedLayout
BroadcastBandedBlockBandedLayout = LazyArraysBlockBandedMatricesExt.BroadcastBandedBlockBandedLayout
LazyBandedBlockBandedLayout = LazyArraysBlockBandedMatricesExt.LazyBandedBlockBandedLayout
LazyBlockBandedLayout = LazyArraysBlockBandedMatricesExt.LazyBlockBandedLayout

struct TestLazyStyle{N} <: LazyArrays.AbstractLazyArrayStyle{N} end

@testset "Block" begin
    @testset "BlockBanded and padded" begin
        @test LazyArraysBlockBandedMatricesExt.bandedblockbandedbroadcaststyle(TestLazyStyle{2}()) == LazyArrayStyle{2}()

        A = BlockBandedMatrix{Float64}(undef, 1:4, 1:4, (1,0)); A.data .= randn.();
        D = mortar(Diagonal([randn(k,k) for k=1:4]))
        c = Vcat(randn(3), Zeros(7))
        b = BlockedVector(c, (axes(A,2),))
        @test MemoryLayout(A*b) isa PaddedColumns
        @test MemoryLayout(A*c) isa PaddedColumns
        @test A*b ≈ A*c ≈ Matrix(A)*Vector(b)
        @test D*b ≈ D*c ≈ Matrix(D)*Vector(b)
    end


    @testset "MulBlockBanded" begin
        A = BlockBandedMatrix{Float64}(undef, 1:4, 1:4, (1,0)); A.data .= randn.();
        B = BlockBandedMatrix{Float64}(undef, 1:4, 1:4, (1,1)); B.data .= randn.();
        M = ApplyMatrix(*, A, B)
        @test blockbandwidths(M) == (2,1)
        @test MemoryLayout(M) isa ApplyBlockBandedLayout{typeof(*)}
        @test Base.BroadcastStyle(typeof(M)) isa LazyArrayStyle{2}
        @test BlockBandedMatrix(M) ≈ A*B
        @test arguments(M) == (A,B)
        V = view(M, Block.(1:2), Block.(1:2))
        @test MemoryLayout(V) isa ApplyBlockBandedLayout{typeof(*)}
        @test arguments(V) == (A[Block.(1:2),Block.(1:2)], B[Block.(1:2),Block.(1:2)])
        @test M[Block.(1:2), Block.(1:2)] isa BlockBandedMatrix
    end
    @testset "MulBandedBlockBanded" begin
        A = BandedBlockBandedMatrix{Float64}(undef, 1:4, 1:4, (1,0), (1,0)); A.data .= randn.();
        B = BandedBlockBandedMatrix{Float64}(undef, 1:4, 1:4, (1,1), (1,1)); B.data .= randn.();
        M = ApplyMatrix(*, A, B)
        @test blockbandwidths(M) == (2,1)
        @test subblockbandwidths(M) == (2,1)
        @test MemoryLayout(M) isa ApplyBandedBlockBandedLayout{typeof(*)}
        @test Base.BroadcastStyle(typeof(M)) isa LazyArrayStyle{2}
        @test BandedBlockBandedMatrix(M) ≈ BlockBandedMatrix(M) ≈ A*B
        @test arguments(M) == (A,B)
        V = view(M, Block.(1:2), Block.(1:2))
        @test MemoryLayout(V) isa ApplyBandedBlockBandedLayout{typeof(*)}
        @test arguments(V) == (A[Block.(1:2),Block.(1:2)], B[Block.(1:2),Block.(1:2)])
        @test M[Block.(1:2), Block.(1:2)] isa BandedBlockBandedMatrix
        V = view(M, 1:3, 1:3)
        @test MemoryLayout(V) isa ApplyLayout{typeof(*)}
        @test arguments(V) == (A[1:3,1:3], B[1:3,1:3])
        @test M[1:3, 1:3] ≈ (A*B)[1:3,1:3]

        @test M[Block(2)[1:2],Block(2)[1:2]] isa BandedMatrix
        @test M[Block(2)[1:2],Block(2)] isa BandedMatrix
        @test M[Block(2),Block(2)[1:2]] isa BandedMatrix
        @test M[Block.(1:2), Block.(2:3)] isa BandedBlockBandedMatrix
        @test M[Block(2),Block.(2:3)] isa BlockedArray
        @test M[Block.(2:3),Block(2)] isa BlockedArray
        @test M[Block.(2:3),Block(2)[1:2]] isa BlockedArray
        @test M[Block(2)[1:2],Block.(2:3)] isa BlockedArray
    end

    @testset "BroadcastMatrix" begin
        @testset "BroadcastBlockBanded" begin
            A = BlockBandedMatrix(randn(6,6),1:3,1:3,(1,1))
            B = BroadcastMatrix(*, 2, A)
            @test blockbandwidths(B) == (1,1)
            @test MemoryLayout(B) == BroadcastBlockBandedLayout{typeof(*)}()
            @test BandedBlockBandedMatrix(B) == B == copyto!(BandedBlockBandedMatrix(B), B) == 2*B.args[2]
            @test MemoryLayout(B') isa LazyBlockBandedLayout
            @test BlockBandedMatrix(B') == B'

            x = randn(size(B,2))
            @test B*x ≈ 2A*x

            C = BroadcastMatrix(*, 2, im*A)
            @test MemoryLayout(C') isa LazyBlockBandedLayout
            @test MemoryLayout(transpose(C)) isa LazyBlockBandedLayout

            E = BroadcastMatrix(*, A, 2)
            @test MemoryLayout(E) == BroadcastBlockBandedLayout{typeof(*)}()


            D = Diagonal(BlockedArray(randn(6),1:3))
            @test MemoryLayout(BroadcastMatrix(*, A, D)) isa BroadcastBlockBandedLayout{typeof(*)}
            @test MemoryLayout(BroadcastMatrix(*, D, A)) isa BroadcastBlockBandedLayout{typeof(*)}

            F = BroadcastMatrix(*, A, A)
            @test MemoryLayout(F) == BroadcastBlockBandedLayout{typeof(*)}()
        end
        @testset "BroadcastBandedBlockBanded" begin
            A = BandedBlockBandedMatrix(randn(6,6),1:3,1:3,(1,1),(1,1))

            B = BroadcastMatrix(*, 2, A)
            @test blockbandwidths(B) == (1,1)
            @test subblockbandwidths(B) == (1,1)
            @test MemoryLayout(B) == BroadcastBandedBlockBandedLayout{typeof(*)}()
            @test BandedBlockBandedMatrix(B) == B == copyto!(BandedBlockBandedMatrix(B), B) == 2*B.args[2]
            @test MemoryLayout(B') isa LazyBandedBlockBandedLayout
            @test BandedBlockBandedMatrix(B') == B'
            @test MemoryLayout(Symmetric(B)) isa LazyBandedBlockBandedLayout
            @test MemoryLayout(Hermitian(B)) isa LazyBandedBlockBandedLayout

            C = BroadcastMatrix(*, 2, im*A)
            @test MemoryLayout(C') isa LazyBandedBlockBandedLayout
            @test MemoryLayout(transpose(C)) isa LazyBandedBlockBandedLayout

            E = BroadcastMatrix(*, A, 2)
            @test MemoryLayout(E) == BroadcastBandedBlockBandedLayout{typeof(*)}()
            @test blockbandwidths(E) == (1,1)
            @test subblockbandwidths(E) == (1,1)

            D = Diagonal(BlockedArray(randn(6),1:3))
            @test MemoryLayout(BroadcastMatrix(*, A, D)) isa BroadcastBandedBlockBandedLayout{typeof(*)}
            @test MemoryLayout(BroadcastMatrix(*, D, A)) isa BroadcastBandedBlockBandedLayout{typeof(*)}

            F = BroadcastMatrix(*, Ones(axes(A,1)), A)
            @test blockbandwidths(F) == (1,1)
            @test subblockbandwidths(F) == (1,1)
            @test F == A
        end

        @testset "broadcast ±" begin
            A = BandedBlockBandedMatrix(randn(10,10),1:4,1:4,(1,2),(2,1))
            @test blockbandwidths(BroadcastArray(+, A, A)) == (1,2)
            @test blockbandwidths(BroadcastArray(-, A, 2A)) == (1,2)
            @test subblockbandwidths(BroadcastArray(+, A, A)) == (2,1)
            @test subblockbandwidths(BroadcastArray(-, A, 2A)) == (2,1)
        end

        @testset "non-sparse broadcast" begin
            A = BandedBlockBandedMatrix(randn(10,10),1:4,1:4,(1,2),(2,1))
            E = BroadcastArray(exp, A)
            @test MemoryLayout(E) isa BroadcastLayout
        end

        @testset "broadcast *" begin
            A = BandedBlockBandedMatrix(randn(10,10),1:4,1:4,(1,2),(2,1))
            M = BroadcastArray(*, A, A)
            @test MemoryLayout(M) isa BroadcastBandedBlockBandedLayout
            @test M == A .* A
            @test blockbandwidths(A) == (1,2)
            @test subblockbandwidths(A) == (2,1)
            @test M[Block.(1:2), Block.(1:2)] == (A.*A)[Block.(1:2), Block.(1:2)]

            A = BlockBandedMatrix(randn(10,10),1:4,1:4,(1,2))
            M = BroadcastArray(*, A, A)
            @test MemoryLayout(M) isa BroadcastBlockBandedLayout
            @test M == A .* A
            @test blockbandwidths(A) == (1,2)
            @test M[Block.(1:2), Block.(1:2)] == (A.*A)[Block.(1:2), Block.(1:2)]
        end

        @testset "generalise broadcast" begin
            B = BlockBandedMatrix(randn(10,10),1:4,1:4,(1,2))
            BB = BandedBlockBandedMatrix(randn(10,10),1:4,1:4,(1,2),(2,1))
            for A in (B, UpperTriangular(B))
                @test MemoryLayout(BroadcastMatrix(-, A)) isa BroadcastBlockBandedLayout
                @test MemoryLayout(BroadcastMatrix(-, A, A)) isa BroadcastBlockBandedLayout
                @test MemoryLayout(BroadcastMatrix(abs, A)) isa BroadcastBlockBandedLayout
                @test MemoryLayout(BroadcastMatrix(cos, A)) isa BroadcastLayout
            end

            for A in (BB, UpperTriangular(BB))
                @test MemoryLayout(BroadcastMatrix(-, A)) isa BroadcastBandedBlockBandedLayout
                @test MemoryLayout(BroadcastMatrix(-, A, A)) isa BroadcastBandedBlockBandedLayout
                @test MemoryLayout(BroadcastMatrix(abs, A)) isa BroadcastBandedBlockBandedLayout
                @test MemoryLayout(BroadcastMatrix(cos, A)) isa BroadcastLayout
            end
        end
    end



    @testset "Apply block indexing" begin
        B = BandedBlockBandedMatrix(randn(6,6),1:3,1:3,(1,1),(1,1))
        A = ApplyArray(+, B, B)
        @test exp.(view(A,Block.(1:3),Block.(1:3))) == exp.(A)
        @test exp.(view(A,Block.(1:3),2)) == exp.(A)[Block.(1:3),2]
        @test exp.(view(A,2,Block.(1:3))) == exp.(A)[2,Block.(1:3)]
    end

    @testset "cache" begin
        A = BlockBandedMatrix(randn(10,10),1:4,1:4,(1,2))
        M = BroadcastArray(*, A, A)
        C = cache(M);
        @test C.data isa BlockBandedMatrix
        resizedata!(C, Block(2), Block(2));
        @test C.data[Block.(1:2), Block.(1:2)] == M[Block.(1:2), Block.(1:2)]
        resizedata!(C, 4, 4);
        @test C.data[Block.(1:3), Block.(1:3)] == M[Block.(1:3), Block.(1:3)]
    end

    @testset "Muls" begin
        A = BlockBandedMatrix(randn(10,10),1:4,1:4,(1,2))
        B = BroadcastArray(*, A, A)
        M = ApplyArray(*, A, A)
        N = BroadcastArray(*, randn(size(A)),  randn(size(A)))
        D = Diagonal(1:10)
        MA = ApplyArray(*, randn(10,10), randn(10,10))
        P = ApplyArray(+, randn(10,10), randn(10,10))

        @test B*B ≈ Matrix(B)^2
        @test B*A ≈ Matrix(B)*A
        @test A*B ≈ A*Matrix(B)
        @test B*N ≈ Matrix(B)*Matrix(N)
        @test N*B ≈ Matrix(N)*Matrix(B)
        @test B*D ≈ Matrix(B)*D
        @test D*B ≈ D*Matrix(B)
        @test B*M ≈ B*A^2
        @test M*B ≈ A^2*B

        @test B*Zeros(10) isa Zeros
        @test mul(B,Zeros(10)) isa Zeros
        @test Zeros(10)'*B isa Adjoint{<:Any,<:Zeros}
        @test mul(Zeros(10)',B) isa Adjoint{<:Any,<:Zeros}

        @test B*Eye(10) ≡ Eye(10)*B ≡ B
        @test simplifiable(*, B, Eye(10)) isa Val{true}
        @test simplifiable(*, Eye(10), B) isa Val{true}

        @test B*Diagonal(Fill(2,10)) == Diagonal(Fill(2,10))*B == 2B

        @test M*M ≈ A^4
        @test M*B ≈ A^2*B
        @test B*M ≈ B*A^2
        @test M*N ≈ A^2*N
        @test N*M ≈ N*A^2

        @test MA * B ≈ MA * Matrix(B)
        @test B * MA ≈ Matrix(B) * MA
        @test MA * M ≈ MA * Matrix(M)
        @test M * MA ≈ Matrix(M) * MA
        @test P * B ≈ P * Matrix(B)
        @test B * P ≈ Matrix(B) * P
        @test P * M ≈ P * Matrix(M)
        @test M * P ≈ Matrix(M) * P

        Ai = ApplyArray(inv, A)

        @test Ai * M ≈ A\M
        @test Ai * B ≈ A\B

        @test M \ M ≈ inv(M) * M ≈ I

        @test ApplyArray(\, M, M) * M ≈ M

        x = randn(10)
        @test M * x ≈ Matrix(M) * x
    end

    @testset "islazy" begin
        A = BlockBandedMatrix(randn(10,10),1:4,1:4,(1,2))
        M = ApplyArray(*, A, A)
        @test islazy(M) isa Val{true}
    end

    @testset "* with 1 arg" begin
        A = BandedBlockBandedMatrix{Float64}(undef, 1:4, 1:4, (1,0), (1,2)); A.data .= randn.();
        M = ApplyMatrix(*, A)
        @test blockbandwidths(M) == (1,0)
        @test subblockbandwidths(M) == (1,2)
    end

    @testset "lazy data" begin
        l , u = 1,1
        λ , μ = 1,1
        N = M = 4
        cols = rows = 1:N
        data = Vcat(randn(2,10), randn(7,10))
        A = _BandedBlockBandedMatrix(data, rows,cols, (l,u), (λ,μ))
        @test MemoryLayout(A) isa BandedBlockBandedColumns{LazyLayout}

        A = _BandedBlockBandedMatrix(BroadcastArray(exp,randn(9,10)), rows,cols, (l,u), (λ,μ))
        @test MemoryLayout(A) isa BandedBlockBandedColumns{LazyLayout}

        # the data of an adjoint (transpose) is still lazy, including for complex entries
        @test MemoryLayout(A') isa BandedBlockBandedRows{LazyLayout}
        @test MemoryLayout(transpose(A)) isa BandedBlockBandedRows{LazyLayout}

        C = _BandedBlockBandedMatrix(BroadcastArray(exp,randn(ComplexF64,9,10)), rows,cols, (l,u), (λ,μ))
        @test MemoryLayout(C) isa BandedBlockBandedColumns{LazyLayout}
        @test MemoryLayout(C') isa BandedBlockBandedRows{LazyLayout}
        @test MemoryLayout(transpose(C)) isa BandedBlockBandedRows{LazyLayout}
    end

    @testset "lazy blockbanded * lazy banded" begin
        B = BandedBlockBandedMatrix(randn(6,6),1:3,1:3,(1,1),(1,1))
        C = brandn(6,6,1,1)
        A = BroadcastArray(+, B, B)
        D = ApplyArray(*, C, C)
        @test A*D == A*C*C
        @test D*A == C*C*A
    end

    @testset "copyto! of lazy banded * blockbanded * lazy banded" begin
        # materializing the product returns the same lazy product, which used to cause a StackOverflowError
        A = BandedMatrices._BandedMatrix(BroadcastArray(exp, randn(3,10)), 10, 1, 1)
        B = BandedBlockBandedMatrix(randn(10,10), 1:4, 1:4, (1,1), (1,1))
        M = ApplyArray(*, A', B, A)
        @test typeof(A'*B*A) == typeof(M)
        @test Matrix(M) ≈ Matrix(A)'*Matrix(B)*Matrix(A)
        @test Matrix(A'*B*A) ≈ Matrix(A)'*Matrix(B)*Matrix(A)
    end

    @testset "block indexing of banded * banded with blocked axes" begin
        A = BandedMatrices._BandedMatrix(BlockedMatrix(randn(3,6), [3], 1:3), blockedrange(1:3), 1, 1)
        M = ApplyArray(*, A, A)
        @test MemoryLayout(M) isa LazyArrays.ApplyBandedLayout{typeof(*)}
        B = M[Block.(1:2), Block.(1:3)]
        @test B isa BandedMatrix
        @test blockisequal(axes(B), (axes(A,1)[Block.(1:2)], axes(A,2)[Block.(1:3)]))
        @test B ≈ (Matrix(A)*Matrix(A))[1:3,1:6]
        @test B[Block(2,3)] ≈ (Matrix(A)*Matrix(A))[2:3,4:6]
        @test M[Block.(2:3), Block.(1:2)] ≈ (Matrix(A)*Matrix(A))[2:6,1:3]
        @test BandedMatrix(view(M, Block.(1:2), Block.(1:3))) ≈ (Matrix(A)*Matrix(A))[1:3,1:6]
    end

    @testset "block indexing of products with incompatible inner blocks" begin
        B = BlockedArray(randn(6,6), 1:3, 1:3)
        C = BlockedArray(randn(6,6), [2,1,3], [3,3])
        # unblocked inner axes are given the blocks of the neighbouring factor
        M = ApplyArray(*, B, randn(6,6), B)
        @test M[Block.(1:2), Block.(2:3)] ≈ Matrix(M)[1:3, 2:6]
        M = ApplyArray(*, B, Diagonal(randn(6)), B)
        @test M[Block.(1:2), Block.(2:3)] ≈ Matrix(M)[1:3, 2:6]
        # unblocked on both sides are left unchanged
        M = ApplyArray(*, B, randn(6,6), randn(6,6), B)
        @test M[Block.(1:2), Block.(2:3)] ≈ Matrix(M)[1:3, 2:6]
        # different blocks are combined
        M = ApplyArray(*, B, C)
        @test M[Block.(2:3), Block.(1:2)] ≈ Matrix(M)[2:6, 1:6]
        @test M[Block.(1:1), Block.(2:2)] ≈ Matrix(M)[1:1, 4:6]
        # different infinite blocks cannot be combined
        @test_throws ArgumentError LazyArraysBlockArraysExt._mul_innerblockaxis(BlockedOneTo(OneToInf()), BlockedOneTo(2:ℵ₀))
    end

    @testset "arguments of BlockedArray wrapping a lazy banded or block-banded product" begin
        A = ApplyArray(*, brand(6,6,1,1), brand(6,6,1,1))
        B = BlockBandedMatrix(randn(6,6), [3,3], [3,3], (1,1))
        C = BandedBlockBandedMatrix(randn(6,6), [3,3], [3,3], (1,1), (1,1))
        for M in (A, ApplyArray(*, B, B), ApplyArray(*, C, C))
            P = BlockedArray(M, [2,4], [3,3])
            @test arguments(P) == arguments(M)
            @test P[1:3,2:5] ≈ Matrix(M)[1:3,2:5]
        end
    end

    @testset "sums times lazy block-banded" begin
        A = BandedBlockBandedMatrix{Float64}(undef, 1:4, 1:4, (1,0), (1,0)); A.data .= randn.();
        B = BandedBlockBandedMatrix{Float64}(undef, 1:4, 1:4, (1,1), (1,1)); B.data .= randn.();
        M = ApplyMatrix(*, A, B)
        @test MemoryLayout(M) isa ApplyBandedBlockBandedLayout{typeof(*)}
        for op in (+, -)
            S = BroadcastArray(op, randn(10,10), randn(10,10))
            @test MemoryLayout(S) isa BroadcastLayout{typeof(op)}
            @test S * M ≈ Matrix(S) * Matrix(M)
            @test M * S ≈ Matrix(M) * Matrix(S)
        end
    end
end

end # module