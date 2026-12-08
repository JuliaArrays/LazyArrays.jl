module LazyArraysBlockArraysExt

using BlockArrays
using LazyArrays
using LazyArrays.ArrayLayouts
using LazyArrays.FillArrays
using LazyArrays.LinearAlgebra
import LazyArrays: resizedata!, paddeddata, paddeddata_axes, arguments, call,
                    AbstractLazyArrayStyle, LazyArrayStyle, CachedVector, AbstractPaddedLayout, PaddedLayout, PaddedRows, PaddedColumns, BroadcastLayout,
                    AbstractCachedVector, AbstractCachedMatrix, AbstractCachedArray, setindex, applybroadcaststyle, _argsindices, _vcat_firstinds, __view_hcat,
                    ApplyLayout, ApplyBandedLayout, cache_layout, applied_eltype, applylayout, applied_ndims, broadcast_deblock
import ArrayLayouts: sub_materialize
import Base: getindex, setindex!, BroadcastStyle, broadcasted, OneTo, axes, size, view, resize!, Slice
import BlockArrays: AbstractBlockStyle, AbstractBlockedUnitRange, blockcolsupport, blockrowsupport, BlockSlice, BlockIndexRange, AbstractBlockLayout, blockvec, sortedunion

BlockArrays._broadcaststyle(S::AbstractLazyArrayStyle{1}) = S

# the dimensions may differ, e.g. when broadcasting a BlockedVector with a lazy matrix. Otherwise the styles
# conflict and the broadcast is materialized, which never finishes for infinite arrays.
BroadcastStyle(::AbstractLazyArrayStyle{M}, ::AbstractBlockStyle{N}) where {M,N} = LazyArrayStyle(Val(max(M,N)))

BroadcastStyle(::Type{<:SubArray{<:Any,N,<:ApplyArray,I}}) where {N,I<:Tuple{BlockSlice{<:Any,<:Any,<:AbstractBlockedUnitRange},Vararg{Any}}} = LazyArrayStyle{N}()
BroadcastStyle(::Type{<:SubArray{<:Any,N,<:ApplyArray,I}}) where {N,I<:Tuple{BlockSlice{<:Any,<:Any,<:AbstractBlockedUnitRange},BlockSlice{<:Any,<:Any,<:AbstractBlockedUnitRange},Vararg{Any}}} = LazyArrayStyle{N}()
BroadcastStyle(::Type{<:SubArray{<:Any,N,<:ApplyArray,I}}) where {N,I<:Tuple{Any,BlockSlice{<:Any,<:Any,<:AbstractBlockedUnitRange},Vararg{Any}}} = LazyArrayStyle{N}()
###
# Specialised multiplication for arrays padded for zeros
# needed for ∞-dimensional banded linear algebra
###


# make sure data is big enough for blocksize
function _block_paddeddata(C::CachedVector, data::AbstractVector, n)
    if n > length(data)
        resizedata!(C,n)
        data = paddeddata(C)
    end
    data
end

_block_paddeddata(C, data::Union{Number,AbstractVector}, n) = Vcat(data, Zeros{eltype(data)}(n-length(data)))
_block_paddeddata(C, data::Union{Number,AbstractMatrix}, n, m) = PaddedArray(data, n, m)

function resizedata!(P::BlockedVector, n::Integer)
    ax = axes(P,1)
    N = findblock(ax,n)
    resizedata!(P.blocks, last(ax[N]))
    P
end

function paddeddata(P::BlockedVector)
    C = P.blocks
    ax = axes(P,1)
    data = paddeddata(C)
    N = findblock(ax,max(length(data),1))
    n = last(ax[N])
    BlockedVector(_block_paddeddata(C, data, n), (ax[Block(1):N],))
end

function paddeddata_axes((ax,)::Tuple{AbstractBlockedUnitRange}, A)
    data = A.args[2]
    N = findblock(ax,max(length(data),1))
    n = last(ax[N])
    BlockedVector(_block_paddeddata(nothing, data, n), (ax[Block(1):N],))
end

function paddeddata(P::BlockedMatrix)
    C = P.blocks
    ax,bx = axes(P)
    data = paddeddata(C)
    N = findblock(ax,max(size(data,1),1))
    M = findblock(bx,max(size(data,2),1))
    n,m = last(ax[N]),last(bx[M])
    BlockedArray(_block_paddeddata(C, data, n, m), (ax[Block(1):N],bx[Block(1):M]))
end

blockcolsupport(::AbstractPaddedLayout, A, j) = Block.(OneTo(blocksize(paddeddata(A),1)))
blockrowsupport(::AbstractPaddedLayout, A, k) = Block.(OneTo(blocksize(paddeddata(A),2)))

function sub_materialize(::PaddedColumns, v::AbstractVector{T}, ax::Tuple{AbstractBlockedUnitRange}) where T
    dat = paddeddata(v)
    BlockedVector(Vcat(sub_materialize(dat), Zeros{T}(length(v) - length(dat))), ax)
end

function sub_materialize(::AbstractPaddedLayout, V::AbstractMatrix{T}, ::Tuple{AbstractBlockedUnitRange,AbstractUnitRange}) where T
    dat = paddeddata(V)
    ApplyMatrix{T}(setindex, Zeros{T}(axes(V)), sub_materialize(dat), axes(dat)...)
end

function sub_materialize(::AbstractPaddedLayout, V::AbstractMatrix{T}, ::Tuple{AbstractBlockedUnitRange,AbstractBlockedUnitRange}) where T
    dat = paddeddata(V)
    ApplyMatrix{T}(setindex, Zeros{T}(axes(V)), sub_materialize(dat), axes(dat)...)
end

function sub_materialize(::AbstractPaddedLayout, V::AbstractMatrix{T}, ::Tuple{AbstractUnitRange,AbstractBlockedUnitRange}) where T
    dat = paddeddata(V)
    ApplyMatrix{T}(setindex, Zeros{T}(axes(V)), sub_materialize(dat), axes(dat)...)
end


BroadcastStyle(M::Type{<:SubArray{<:Any,N,<:ApplyArray,I}}) where {N,I<:Tuple{BlockSlice{<:Any,<:AbstractBlockedUnitRange},Vararg{Any}}} = applybroadcaststyle(M, MemoryLayout(M))
BroadcastStyle(M::Type{<:SubArray{<:Any,N,<:ApplyArray,I}}) where {N,I<:Tuple{BlockSlice{<:Any,<:AbstractBlockedUnitRange},BlockSlice{<:Any,<:AbstractBlockedUnitRange},Vararg{Any}}} = applybroadcaststyle(M, MemoryLayout(M))
BroadcastStyle(M::Type{<:SubArray{<:Any,N,<:ApplyArray,I}}) where {N,I<:Tuple{Any,BlockSlice{<:Any,<:AbstractBlockedUnitRange},Vararg{Any}}} = applybroadcaststyle(M, MemoryLayout(M))

getindex(A::ApplyMatrix{<:Any,typeof(*)}, kr::BlockRange{1}, jr::BlockRange{1}) = _mul_blockrange_getindex(MemoryLayout(A), A, kr, jr)

function _mul_blockrange_getindex(_, A, kr, jr)
    args = _mul_blockcompatible_args(A.args)
    kjr = intersect.(LazyArrays._mul_args_rows(kr, args...), LazyArrays._mul_args_cols(jr, reverse(args)...))
    *(map(getindex, args, (kr, kjr...), (kjr..., jr))...)
end

# The block supports of consecutive factors only line up if the inner axes have the same blocks,
# so wrap factors in a BlockedArray where necessary.
_mul_innerblockaxis(a::AbstractBlockedUnitRange, b::AbstractBlockedUnitRange) = blockisequal(a, b) ? a : _mul_combine_blockaxes(a, b, length(a))
_mul_innerblockaxis(a::AbstractBlockedUnitRange, _) = a
_mul_innerblockaxis(_, b::AbstractBlockedUnitRange) = b
_mul_innerblockaxis(a, _) = a
_mul_combine_blockaxes(a, b, ::Int) = BlockArrays.combine_blockaxes(a, b)
_mul_combine_blockaxes(a, b, _) = throw(ArgumentError("Cannot combine different infinite block structures"))

_mul_sameblocks(a, b) = a === b
_mul_sameblocks(a::AbstractBlockedUnitRange, b::AbstractBlockedUnitRange) = blockisequal(a, b)
_mul_blockwrap(a, k, j) = _mul_sameblocks(axes(a,1), k) && _mul_sameblocks(axes(a,2), j) ? a : _mul_blockedarray(a, k, j)
_mul_blockedarray(a, k, j) = BlockedArray(a, (k, j))
# keep a Diagonal so that it is recognised as block-diagonal
_mul_blockedarray(a::Diagonal, k, j) = _mul_sameblocks(k, j) ? Diagonal(BlockedVector(a.diag, (k,))) : BlockedArray(a, (k, j))

function _mul_blockcompatible_args(args)
    inner = map(_mul_innerblockaxis, map(a -> axes(a,2), Base.front(args)), map(a -> axes(a,1), Base.tail(args)))
    map(_mul_blockwrap, args, (axes(first(args),1), inner...), (inner..., axes(last(args),2)))
end

# products of banded matrices are materialized via their layout, e.g., as a BandedMatrix with blocked axes
_mul_blockrange_getindex(::ApplyBandedLayout{typeof(*)}, A, kr, jr) = ArrayLayouts.layout_getindex(A, kr, jr)

call(lay::BroadcastLayout, a::BlockedArray) = call(lay, a.blocks)

resizedata!(lay1, lay2, B::AbstractMatrix, N::Block{2}) = resizedata!(lay1, lay2, B, Block.(N.n)...)

function resizedata!(lay1, lay2, B::AbstractMatrix{T}, N::Block{1}, M::Block{1}) where T<:Number
    (Int(N) ≤ 0 || Int(M) ≤ 0) && return B
    @boundscheck (N in blockaxes(B,1) && M in blockaxes(B,2)) || throw(ArgumentError("Cannot resize to ($N,$M) which is beyond size $(blocksize(B))"))


    N_max, M_max = Block.(blocksize(B))
    # increase size of array if necessary
    olddata = B.data
    ν,μ = B.datasize
    N_old = ν == 0 ? Block(0) : findblock(axes(B)[1], ν)
    M_old = μ == 0 ? Block(0) : findblock(axes(B)[2], μ)
    N,M = max(N_old,N),max(M_old,M)

    n,m = last.(getindex.(axes(B), (N,M)))
    resizedata!(B, n, m)

    B
end

# Use memory laout for sub-blocks
@inline getindex(A::AbstractCachedMatrix, kr::Colon, jr::Block{1}) = ArrayLayouts.layout_getindex(A, kr, jr)
@inline getindex(A::AbstractCachedMatrix, kr::Block{1}, jr::Colon) = ArrayLayouts.layout_getindex(A, kr, jr)
@inline getindex(A::AbstractCachedMatrix, kr::Block{1}, jr::AbstractVector) = ArrayLayouts.layout_getindex(A, kr, jr)
@inline getindex(A::AbstractCachedArray{T,N}, kr::Block{1}, jrs...) where {T,N} = ArrayLayouts.layout_getindex(A, kr, jrs...)
@inline function getindex(A::AbstractCachedArray{T,N}, block::Block{N}) where {T,N}
    @boundscheck checkbounds(A, block)
    resizedata!(A, block)
    A.data[getindex.(axes(A), Block.(block.n))...]
end

@inline getindex(A::AbstractCachedMatrix, kr::AbstractVector, jr::Block) = ArrayLayouts.layout_getindex(A, kr, jr)
@inline getindex(A::AbstractCachedMatrix, kr::BlockRange{1}, jr::BlockRange{1}) = ArrayLayouts.layout_getindex(A, kr, jr)

# the generic getindex(::AbstractCachedVector, I) treats I as integer indices, so we route block indexing via the layout
@inline getindex(A::AbstractCachedVector, kr::Block{1}) = ArrayLayouts.layout_getindex(A, kr)
@inline getindex(A::AbstractCachedVector, kr::AbstractVector{<:Block{1}}) = ArrayLayouts.layout_getindex(A, kr)
@inline getindex(A::AbstractCachedVector, K::BlockIndexRange{1}) = ArrayLayouts.layout_getindex(A, K)
@inline getindex(A::AbstractCachedArray{T,N}, K::BlockIndexRange{N}) where {T,N} = ArrayLayouts.layout_getindex(A, K)
Base.@propagate_inbounds getindex(A::AbstractCachedVector, K::BlockIndex{1}) = A[to_indices(A, (K,))...]
Base.@propagate_inbounds getindex(A::AbstractCachedArray{T,N}, K::BlockIndex{N}) where {T,N} = A[to_indices(A, (K,))...]
Base.@propagate_inbounds getindex(A::AbstractCachedMatrix, K::BlockIndex{1}, J::BlockIndex{1}) = A[to_indices(A, (K, J))...]

###
# BlockedArray apply
###

arguments(LAY::MemoryLayout, A::BlockedArray) = arguments(LAY, A.blocks)
# disambiguate from arguments(::ApplyBandedLayout, A) in LazyArraysBandedMatricesExt
arguments(LAY::ApplyBandedLayout, A::BlockedArray) = arguments(LAY, A.blocks)

###
# work around bug in dat
###

LazyArrays._lazy_getindex(dat::BlockedArray, kr::UnitRange) = view(dat.blocks,kr)
LazyArrays._lazy_getindex(dat::BlockedArray, kr::OneTo) = view(dat.blocks,kr)


##
# support Inf Block ranges
broadcasted(::AbstractLazyArrayStyle{1}, ::Type{Block}, r::AbstractUnitRange) = Block(first(r)):Block(last(r))
broadcasted(::AbstractLazyArrayStyle{1}, ::Type{Int}, block_range::BlockRange{1}) = first(block_range.indices)
broadcasted(::AbstractLazyArrayStyle{0}, ::Type{Int}, block::Block{1}) = Int(block)


Base.in(K::Block, B::BroadcastVector{<:Block,Type{Block}}) = Int(K) in B.args[1]


###
# Concat
###

LazyArrays._vcat_sub_arguments(lay::ApplyLayout{typeof(vcat)}, A, V, kr::BlockSlice{<:BlockRange{1}}) =
    arguments(lay, A)[Int.(kr.block)]


_split2blocks(KR) = ()
function _split2blocks(KR, ax::OneTo, C...)
    if isempty(KR)
        (Base.OneTo(0), _split2blocks(Block.(1:0), C...)...)
    elseif first(KR) ≠ Block(1)
        (Base.OneTo(0), _split2blocks((KR[1] - Block(1)):(KR[end] - Block(1)), C...)...)
    elseif length(KR) == 1
        (ax, _split2blocks(Block.(1:0), C...)...)
    else
        (ax, _split2blocks((KR[2]- Block(1)):(KR[end]-Block(1)), C...)...)
    end
end
function _split2blocks(KR, A, C...)
    M = blocklength(A)
    if Int(last(KR)) ≤ M
        (KR, _split2blocks(Block.(1:0), C...)...)
    else
        (KR[1]:Block(M), _split2blocks(Block(max(1, Int(first(KR))-M)):(last(KR)-Block(M)), C...)...)
    end
end

const Block1 = Block{1,Int}
const BlockRange1{R<:AbstractUnitRange{Int}} = BlockRange{1,Tuple{R}}
const BlockIndexRange1{R<:AbstractUnitRange{Int}} = BlockIndexRange{1,Tuple{R}}


function arguments(lay::ApplyLayout{typeof(vcat)}, V::SubArray{<:Any,1,<:Any,<:Tuple{BlockSlice{<:BlockRange1}}})
    kr, = parentindices(V)
    P = parent(V)
    a = arguments(lay, P)
    KR = _split2blocks(kr.block, axes.(a,1)...)
    filter(!isempty,getindex.(a, KR))
end


function arguments(lay::ApplyLayout{typeof(vcat)}, V::SubArray{<:Any,2,<:Any,<:Tuple{BlockSlice{<:BlockRange1},BlockSlice}})
    kr, jr = parentindices(V)
    P = parent(V)
    a = arguments(lay, P)
    KR = _split2blocks(kr.block, axes.(a,1)...)
    filter(!isempty,getindex.(a, KR, Ref(jr.block)))
end

function arguments(lay::ApplyLayout{typeof(hcat)}, V::SubArray{<:Any,2,<:Any,<:Tuple{BlockSlice,BlockSlice{<:BlockRange1}}})
    kr, jr = parentindices(V)
    P = parent(V)
    a = arguments(lay, P)
    JR = _split2blocks(jr.block, axes.(a,2)...)
    filter(!isempty,getindex.(a, Ref(kr.block), JR))
end

function arguments(lay::ApplyLayout{typeof(hcat)}, V::SubArray{<:Any,2,<:Any,<:Tuple{BlockSlice{<:BlockRange1},BlockSlice{<:Block1}}})
    kr, jr = parentindices(V)
    J = jr.block
    P = parent(V)
    arguments(lay, view(P,kr,J:J))
end

# The blocks of a BlockedArray need not align with the arguments of the concatenation it wraps,
# e.g. BlockedVector(Vcat(1.0, x), [2, ...]), so block-indexing the arguments is invalid.
# Instead we index the wrapped array by the corresponding integers, and restore the blocks when materializing.
_unblockindex(k::BlockSlice) = first(k):last(k)
_unblockindex(::Base.Slice) = Colon()
_unblockindex(k) = k
_unblockedview(V::SubArray{<:Any,N,<:BlockedArray}) where N = view(parent(V).blocks, map(_unblockindex, parentindices(V))...)

for (F, Inds) in ((vcat, Tuple{BlockSlice{<:BlockRange1}}),
                  (vcat, Tuple{BlockSlice{<:BlockRange1},BlockSlice}),
                  (hcat, Tuple{BlockSlice,BlockSlice{<:BlockRange1}}),
                  (hcat, Tuple{BlockSlice{<:BlockRange1},BlockSlice{<:Block1}}))
    @eval arguments(lay::ApplyLayout{typeof($F)}, V::SubArray{<:Any,$(length(Inds.parameters)),<:BlockedArray,<:$Inds}) =
        arguments(lay, _unblockedview(V))
end

for F in (vcat, hcat)
    @eval begin
        sub_materialize(::ApplyLayout{typeof($F)}, V::SubArray{<:Any,1,<:BlockedArray}, ax::Tuple{AbstractBlockedUnitRange}) =
            BlockedArray(sub_materialize(_unblockedview(V)), ax)
        sub_materialize(::ApplyLayout{typeof($F)}, V::SubArray{<:Any,2,<:BlockedArray}, ax::Tuple{AbstractBlockedUnitRange,AbstractBlockedUnitRange}) =
            BlockedArray(sub_materialize(_unblockedview(V)), ax)
        sub_materialize(::ApplyLayout{typeof($F)}, V::SubArray{<:Any,2,<:BlockedArray}, ax::Tuple{AbstractBlockedUnitRange,AbstractUnitRange}) =
            BlockedArray(sub_materialize(_unblockedview(V)), ax)
        sub_materialize(::ApplyLayout{typeof($F)}, V::SubArray{<:Any,2,<:BlockedArray}, ax::Tuple{AbstractUnitRange,AbstractBlockedUnitRange}) =
            BlockedArray(sub_materialize(_unblockedview(V)), ax)
    end
end

# Similarly, the arguments of a broadcast wrapped in a BlockedArray cannot be indexed by the blocks of the BlockedArray,
# so we materialize the wrapped broadcast by the corresponding integers and restore the blocks.
_restoreblocks(A, _) = A
_restoreblocks(A, ax::Tuple{AbstractBlockedUnitRange}) = BlockedArray(A, ax)
_restoreblocks(A, ax::Tuple{AbstractBlockedUnitRange,AbstractUnitRange}) = BlockedArray(A, ax)
_restoreblocks(A, ax::Tuple{AbstractUnitRange,AbstractBlockedUnitRange}) = BlockedArray(A, ax)
_restoreblocks(A, ax::Tuple{AbstractBlockedUnitRange,AbstractBlockedUnitRange}) = BlockedArray(A, ax)
sub_materialize(::BroadcastLayout, V::SubArray{<:Any,N,<:BlockedArray}) where N = _restoreblocks(sub_materialize(_unblockedview(V)), axes(V))


####
# BlockVec
####
const BlockVec{T, M<:AbstractMatrix{T}} = ApplyVector{T, typeof(blockvec), <:Tuple{M}}

BlockVec{T}(M::AbstractMatrix{T}) where T = ApplyVector{T}(blockvec, M)
BlockVec(M::AbstractMatrix{T}) where T = BlockVec{T}(M)
axes(b::BlockVec) = (blockedrange(Fill(size(b.args[1])...)),)
size(b::BlockVec) = (length(b.args[1]),)
applied_eltype(::typeof(blockvec), A) = eltype(A)
applied_ndims(::typeof(blockvec), A) = 1

view(b::BlockVec, K::Block{1}) = view(b.args[1], :, Int(K))
Base.@propagate_inbounds getindex(b::BlockVec, k::Int) = b.args[1][k]
Base.@propagate_inbounds setindex!(b::BlockVec, v, k::Int) = setindex!(b.args[1], v, k)

_resize!(A::AbstractMatrix, m, n) = A[1:m, 1:n]
_resize!(At::Transpose, m, n) = transpose(transpose(At)[1:n, 1:m])
_resize!(Ac::Adjoint, m, n) = (Ac')[1:n, 1:m]'
resize!(b::BlockVec, K::Block{1}) = BlockVec(_resize!(b.args[1], size(b.args[1],1), Int(K)))

applylayout(::Type{typeof(blockvec)}, ::AbstractPaddedLayout) = PaddedColumns{ApplyLayout{typeof(blockvec)}}()
paddeddata(b::BlockVec) = BlockVec(paddeddata(b.args[1]))

# work around case where padded data is blocked
broadcast_deblock(op, A, B::BlockedArray) = broadcast(op, A, B.blocks)
broadcast_deblock(op, A::BlockedArray, B) = broadcast(op, A.blocks, B)
broadcast_deblock(op, A::BlockedArray, B::BlockedArray) = broadcast(op, A.blocks, B.blocks)

# _reverse_if_neg_step(args, kr::Block{1}) = args
# _reverse_if_neg_step(args, kr::AbstractBlockedUnitRange) = args
# _reverse_if_neg_step(args, kr::BlockRange{1}) = step(Int.(kr)) ≥ 0 ? args : reverse(args)

# function arguments(L::ApplyLayout{typeof(hcat)}, V::SubArray{<:Any,2,<:Any,<:Tuple{Any,BlockSlice}})
#     A = parent(V)
#     args = arguments(L, A)
#     kr,jr = parentindices(V)
#     JR = jr.block
#     sz = blocksize.(args,2)
#     sJR = map(BlockRange, tuple.(intersect.(_argsindices(sz), Ref(Int.(JR)))))
#     sJR2 = broadcast((a,b) -> a .- b .+ 1, sJR, _vcat_firstinds(sz))
#     __view_hcat(_reverse_if_neg_step(args, JR), kr, _reverse_if_neg_step(sJR2, JR))
# end

function _sortedunion_int_vcat(A, B)
    a,b = A.args
    c,d = B.args
    r = sortedunion(b, d)

    # following not possible since A and B are assumed to be sorted
    # if a ∈ r && c ∈ r
    #     r
    # else
    if a ∈ r || a == c
        Vcat(c, r)
    elseif c ∈ r
        Vcat(a, r)
    else
        Vcat(min(a,c), max(a,c), r)
    end
end

sortedunion(A::Vcat{Int,1,<:Tuple{Int,AbstractVector{Int}}}, B::Vcat{Int,1,<:Tuple{Int,AbstractVector{Int}}}) = _sortedunion_int_vcat(A, B)

# needed temporarily to avoid ambiguity from type piracy.
sortedunion(A::Vcat{Int,1,<:Tuple{Int,AbstractRange{Int}}}, B::Vcat{Int,1,<:Tuple{Int,AbstractRange{Int}}}) = _sortedunion_int_vcat(A, B)

function sortedunion(A::Vcat{Int,1,<:Tuple{Int,AbstractVector{Int}}}, B::AbstractVector{Int})
    a,b = A.args
    r = sortedunion(b, B)
    if a ∈ r
        r
    else
        Vcat(a, r)
    end
end

sortedunion(B::AbstractVector{Int}, A::Vcat{Int,1,<:Tuple{Int,AbstractVector{Int}}}) = sortedunion(A, B)

end

