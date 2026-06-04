### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ a98b90ea-4a0d-11f1-8c42-c1f6faf7ac11
begin
	import CSV
	using DataFrames
	using SparseArrays
	# using LinearAlgebra
	using CairoMakie
	import ColorSchemes
	# using Distances
	# using Clustering: hclust
	# using Discretizers
	import Random
	using Distributions
	using PlutoUI # (table of contents in the notebook)
	using KernelDensity: kde
	using ProgressLogging # progress meter for the big simulation runs
end

# ╔═╡ 94ecdc00-d94a-4c15-bab7-37e18321dd62
using OrderedCollections: OrderedDict

# ╔═╡ 0fcc6664-2b52-4951-8ba0-5548ca1a4fda
# Tikz displays the graphs a bit more nicely, in a clear topological ordering. It does require that you have pdf2svg and pgf installed though. If you don't, you can just remove or comment out this cell, and the visualisation of the graphs will fall back to another option. (Or install Tikz, of course.)
begin
	using TikzGraphs
	using TikzPictures
end

# ╔═╡ 2120d41d-43c1-4b49-a702-6d423d4f38f6
using BayesNets

# ╔═╡ 22d2f3c6-4e4a-48df-a3e1-258f112ec4c5
md"## Setup"

# ╔═╡ df76c86d-c482-47aa-a4c4-b09717f4498e
import Serialization

# ╔═╡ f8828dcf-9040-4f5a-ac57-c484d302069d
PlutoUI.TableOfContents(; depth=4)

# ╔═╡ 46f62ae2-081f-4dc2-ad07-84eaa66a3704
@progress for i in 1:100
    # Your calculation here
    sleep(0.1)
end

# ╔═╡ 87449652-d96f-4121-93ac-c924b6bee756
# Load the data
begin
	full_data = CSV.read("./LabourInspectionChecklistContent.csv", DataFrame)
	# code noncompliance as Bool, not Int
	full_data.NonCompliance = Bool.(full_data.NonCompliance)
	full_data
end

# ╔═╡ 305087b2-a261-49fd-ba74-79a33befb1e3
# Create list of check items (in order of appearance)
# we include "missing" for the few items of which the actual text is unknown
check_items = [missing; setdiff(unique(full_data.ControlPointTextEnglish), [missing])]

# ╔═╡ 87c52548-6f12-4c95-b706-2d146e25597c
# I assign each check item an `id`, which is just its index in the `check_items` list
check_item_to_id = Dict(item => i for (i, item) in enumerate(check_items))

# ╔═╡ 4e60fa49-6e04-411d-b0aa-1a5b53d6e844
# Create a column that just contains the ids.
check_id_column = [
	check_item_to_id[item] for item in full_data.ControlPointTextEnglish
]

# ╔═╡ a872c079-ad04-445d-ab35-b1a61da97bea
# Put that column into the dataframe.
data_with_check_id = let
	df = copy(full_data)
	df[!, :CheckId] = check_id_column
	df
end;

# ╔═╡ e0127562-ff76-4c36-aa20-141f99c9bcaf
# This function is necessary for the conversion to wide-form data, because there are about 300 cases of a check item being filled both `true` and `false` in the same inspection, so by default the converter doesn't know what to do with that.
function missing_if_non_uniform(v::AbstractVector)
	if length(v) == 1 || reduce(==, v) # all values the same
		return first(v)
	end
	return missing
end

# ╔═╡ 724adf79-7d88-4a5a-a3f6-22d8648ff51b
# Convert to wide data
wide_data = let
	relevant_columns = data_with_check_id[:, Not([:ControlPointText, :ControlPointTextEnglish])]
	df = unstack(
		relevant_columns, #df
		:CheckId, # colkey
		:NonCompliance; #value
		# DISREGARD ANY INCONSISTENT ENTRIES!
		combine = missing_if_non_uniform,
	)
	select!(
		df,
		vcat(
			[
				:InspectionId,
				:InspectionDate,
				:IndustryMainAreaCode,
				:IndustryGroupCode,
				:IndustryAreaCode,
				:IndustryCode,
				:IndustrySubgroupCode,
				:Fylke,
				:Municipality,
				:MunicipalityNumber
			],
			Symbol.(
				collect(
					1:length(check_items)
				)
			)
		)
	)
end

# ╔═╡ 220677b4-8992-441b-b639-81bda332bcb3
md"## Selecting a fully observed submatrix"

# ╔═╡ a71282c6-3d25-4fe9-a084-a759702d0ff4
# the first column that contains an item
WIDE_DATA_FIRST_ITEM_COL = 11

# ╔═╡ 46ae5582-4b46-4221-9c95-d2621ff3653a
wide_mat = Matrix(wide_data[:, WIDE_DATA_FIRST_ITEM_COL:end])

# ╔═╡ 520eba08-52cb-4817-835c-d6ed5cc18dc1
observed_mask = sparse(.!ismissing.(wide_mat))

# ╔═╡ 82458ce2-c6e7-485f-beca-1025cadbf76c
"""
    find_dense_block(observed_mask;
        col_prefilter_min_obs = 20,
        τ_start = 0.5,
        τ_end = 0.95,
        τ_step = 0.05,
        min_rows = 20,
        min_cols = 10,
        max_iters = 50,
        verbose = true
    )

Find a dense submatrix (low-missingness block) using alternating pruning.
Returns a vector of candidate solutions along a Pareto frontier.

Each solution is a NamedTuple:
    (rows, cols, density, n_rows, n_cols, observed_cells)

This is very heuristic, and doesn't take steps that are rather obvious, but I am content with the outcome so leave it at this for now.

Arguments:
- `observed_mask`: Binary matrix with entries `true` iff observed.
- `col_prefilter_min_obs = 20`: Minimum amount of observations required in column for first filtering sweep.
- `τ_start = 0.5`: Initial density threshold.
- `τ_end = 0.95`: Final density threshold.
- `τ_step = 0.05`: Density threshold increase.
- `min_rows= 20`: Hard constraint on the minimum amount of rows that must be kept.
- `min_cols = 10`: Hard constraint on the minimum amount of columns that must be kept.
- `max_iters = 50`: Maximum number of iterations per threshold τ.
- `verbose = true`: Print intermediate results iff `true`.
"""
function find_dense_block(observed_mask;
    col_prefilter_min_obs = 20,
    τ_start = 0.5,
    τ_end = 0.95,
    τ_step = 0.05,
    min_rows = 20,
    min_cols = 10,
    max_iters = 50,
    verbose = true
)

    n_rows, n_cols = size(observed_mask)

    # Step 1: column prefiltering 
    col_obs_counts = vec(sum(observed_mask, dims=1))
    candidate_cols = findall(>=(col_prefilter_min_obs), col_obs_counts)

    if verbose
        println("Prefilter: kept $(length(candidate_cols)) / $n_cols columns")
    end

    # Submatrix view via index sets
    R = collect(1:n_rows)
    C = copy(candidate_cols)

    # Store Pareto solutions
    solutions = NamedTuple[] # not a concrete type

    # Precompute row counts (over all candidate columns initially)
    for τ in τ_start:τ_step:τ_end
        if verbose
            println("\n=== Threshold τ = $(round(τ, digits=3)) ===")
        end

        Rτ = copy(R)
        Cτ = copy(C)

        for iter in 1:max_iters
            old_nR = length(Rτ)
            old_nC = length(Cτ)

            # --- Column update ---
            # Coverage of each column over current rows
            col_cov = vec(sum(observed_mask[Rτ, Cτ], dims=1)) ./ length(Rτ)
            keep_cols_mask = col_cov .>= τ
			
            Cτ = Cτ[keep_cols_mask]

            if length(Cτ) < min_cols
                if (verbose) println("Stopped: too few columns") end
                break
            end

            # --- Row update ---
            row_cov = vec(sum(observed_mask[Rτ, Cτ], dims=2)) ./ length(Cτ)
            keep_rows_mask = row_cov .>= τ
			
            Rτ = Rτ[keep_rows_mask]

            if length(Rτ) < min_rows
                if (verbose) println("Stopped: too few rows") end
                break
            end

            if verbose
                println("Iter $iter → rows=$(length(Rτ)), cols=$(length(Cτ))")
            end

            # Convergence check
            if length(Rτ) == old_nR && length(Cτ) == old_nC
                break
            end
        end

        if length(Rτ) ≥ min_rows && length(Cτ) ≥ min_cols
            observed_cells = sum(observed_mask[Rτ, Cτ])
            total_cells = length(Rτ) * length(Cτ)
            density = observed_cells / total_cells

            push!(solutions, (
                rows = copy(Rτ),
                cols = copy(Cτ),
                density = density,
                n_rows = length(Rτ),
                n_cols = length(Cτ),
                observed_cells = observed_cells
            ))

            if verbose
                println("Saved solution: density=$(round(density, digits=4)), ",
                        "rows=$(length(Rτ)), cols=$(length(Cτ))")
            end
        end
    end

    return solutions
end

# ╔═╡ 811248c0-5cbb-4fda-b45d-2c32ed47c580
# A first selection of 
solutions = find_dense_block(
	observed_mask;
    col_prefilter_min_obs = 30,   # tune this!
    τ_start = 0.05,
    τ_end = 0.95,
    τ_step = 0.05,
    min_rows = 100,
    min_cols = 14,
	max_iters = 50,
    verbose = true
)

# ╔═╡ d08e8aa6-6347-492b-b969-46f5c2ea1f27
prefinal_observed_mask = observed_mask[solutions[end].rows, solutions[end].cols]

# ╔═╡ 3386d175-d9e7-4f18-bdc1-633ce6217992
density(A::AbstractArray{<:Bool, N}) where N = sum(A) / length(A)

# ╔═╡ 72f97929-6804-4356-928a-9005eb5fe5f5
density(prefinal_observed_mask)

# ╔═╡ d79f7456-e7ff-4ca2-8118-2d353f8f6c0c
density_order = sortperm(eachrow(prefinal_observed_mask); by=density, rev=true)

# ╔═╡ 023f1c4b-3602-41f6-a0df-ac9549b1f8a4
sorted_densities = [density(row) for row in eachrow(prefinal_observed_mask)[density_order]]

# ╔═╡ 33654616-2ca4-4236-b2bb-7a29bad1ce79
n_fully_observed_rows = findfirst(<(1), sorted_densities) - 1

# ╔═╡ 7ec43d36-ccf8-478c-b607-fdc562890407
rows_final = solutions[end].rows[density_order[begin:n_fully_observed_rows]]

# ╔═╡ d59a68c2-22b7-47e4-91f8-daf5be650408
mat_cols_final = solutions[end].cols

# ╔═╡ c9d9dd9f-b710-413d-a852-9be680083b13
final_observed_mask = observed_mask[rows_final, mat_cols_final]

# ╔═╡ 9d3d9af6-5102-4503-8ccc-fc4a96374269
# We've selected a final subset that's fully observed! (density == 1)
density(final_observed_mask)

# ╔═╡ 4ebf4fae-3987-4d6d-ac3d-7b3e2bd09ba0
length(final_observed_mask)

# ╔═╡ ac5bb395-2381-4972-a07c-e59a450c6a45
# Why the -1? 
df_cols_final = WIDE_DATA_FIRST_ITEM_COL .+ mat_cols_final .- 1

# ╔═╡ fa44acaf-56bc-42ce-8150-81e4be01eafd
check_items[mat_cols_final]

# ╔═╡ c2fc1adf-16da-48ec-bfc4-22fa874b3c3a
md"### Train-test split"

# ╔═╡ d0373d27-32bd-490e-996c-04d33ea74ef0
train_proportion = 0.6

# ╔═╡ b9537476-bbdb-431b-acbc-e169a447c736
dev_proportion = 0.2

# ╔═╡ c19692c2-41cd-4f3a-add6-16e53b55a9ae
test_proportion = 1 - train_proportion - dev_proportion

# ╔═╡ b379123d-0aa9-4bca-8fd4-fc9d2281d925
function train_test_split(
	n::Integer;
	seed::Integer,
	train_proportion::Real,
	dev_proportion::Real,
	test_proportion::Real,
)
	shuffled = Random.shuffle(Random.Xoshiro(seed), 1:n)
	last_train_index = Int(floor(n*train_proportion))
	last_dev_index = Int(floor(n*(train_proportion+dev_proportion)))
	train_indices = shuffled[begin : last_train_index]
	dev_indices = shuffled[last_train_index + 1 : last_dev_index]
	test_indices = shuffled[last_dev_index : end]
	# Ensure that these indices actually partition all the rows
	@assert Set(train_indices ∪ dev_indices ∪ test_indices) == Set(1:n)
	@assert isempty(train_indices ∩ dev_indices ∩ test_indices)
	return train_indices, dev_indices, test_indices
end

# ╔═╡ f4101f4f-e12a-408e-8412-d8d9502f9497
train_rows, dev_rows, test_rows = train_test_split(
	length(rows_final),
	seed = 123,
	train_proportion = 0.6,
	dev_proportion = 0.2,
	test_proportion = 0.2,
)

# ╔═╡ 5e6e81de-acc8-4574-9af7-7d8a251e5e1b
length.([train_rows, dev_rows, test_rows])

# ╔═╡ 8a87e3bd-0211-4eb0-8507-0f9a2f867727
md"### Creating the final data matrix and dataframe"

# ╔═╡ 4e3de4ab-a742-4715-96a5-656ab9eb1c0d
mat_cols_final_sorted = let
	final_full_mat_unsorted = wide_mat[rows_final, mat_cols_final]
	final_mat_unsorted_train_rows = final_full_mat_unsorted[train_rows, :]
	n = length(train_rows)
	probs = [
		sum(col) / n # dividing by n technically of course does not change the ordering
		for col in eachcol(final_mat_unsorted_train_rows)
	]
	order = sortperm(probs, rev=true)
	mat_cols_final_sorted = mat_cols_final[order]
end

# ╔═╡ ff948521-f5da-48f4-a59d-af82725a361b
# get back the actual data matrix from the row/col inclusion masks
wide_mat_selection = Bool.(wide_mat[rows_final, mat_cols_final_sorted])

# ╔═╡ d92299f6-80a6-4dd7-afe2-1dd9162c0303
let
	lines = ["| # | Check item text | %noncompliant |", "| --- | :--- | ---: |"]
	for (i, item) in enumerate(check_items[mat_cols_final])
		col = wide_mat_selection[train_rows, i]
		non_compliance_percentage = round(sum(col) / length(col) * 100; digits=1)
		push!(lines, "| $i |  $item | $non_compliance_percentage% |")
	end
	Markdown.parse(join(lines, "\n"))
	# join(lines, "\n") |> println
end

# ╔═╡ 1db5dc76-6758-4542-b5da-9edd12c56b3f
# proportion of noncompliance per item:
sum(wide_mat_selection) / length(wide_mat_selection)

# ╔═╡ e1e3759e-bfb3-4027-b6f8-80b8ebe27809
final_selection_df = let
	df = hcat(
		# the inspectee info
		wide_data[
			rows_final, 
			1:WIDE_DATA_FIRST_ITEM_COL-1 # -1 because we need the last non-item col
		],
		# the check items
		wide_data[
			rows_final,
			df_cols_final
		] .|> Bool
	)
	rename!(df, Dict(Symbol(index) => Symbol(i) for (i, index) in enumerate(mat_cols_final_sorted)))
	df
end

# ╔═╡ 710f16a0-6fd8-45cb-9204-43618874f037
let df = describe(final_selection_df)
	L_original_indices = df[11:end, 1]
	order = sortperm(parse.(Int, string.(L_original_indices)))
	X_indices = 1:10
	L_indices = order .+ 10
	df[[X_indices; L_indices], :]
end

# ╔═╡ 211eba49-94d9-47c4-bdb5-a351752f800d
md"## Learning a Bayesian Network

### Train-test split"

# ╔═╡ bdf1cbd4-2fac-4002-9ec4-0846f0b7bb09
# We take into account only IndustryMainAreaCode and the check items
relevant_columns = [[3] ; WIDE_DATA_FIRST_ITEM_COL:ncol(final_selection_df)]
# in fact for now we do only the check items


# ╔═╡ de68eb17-a665-4fc3-b7f5-839b33d9001a


# ╔═╡ 1a53fcf1-04e1-44d5-89b8-0e6b178ea645


# ╔═╡ e22e00bd-765a-4f2a-94f6-227d40280856


# ╔═╡ 83802635-4f5d-42e1-b752-9d5e3687d312
md"## Naive Bayes model"

# ╔═╡ 9814c3f6-9095-4db3-adab-6dc270569e1f
md"## Simulations"

# ╔═╡ ea879a0b-315e-4a12-84ec-51894e904852
"Stores parameters and results for a (full) simulation run, consisting of multiple inspections."
@kwdef struct Simulations
	inspections::DataFrame
	items::Vector{Symbol}
	info::Vector{Symbol} # the column names of the non-check item data
	next_item::Function # the policy that chooses the next item
	stopping_rule::Function
	model::Union{
		DiscreteBayesNet, 
		Dict{Symbol, DiscreteBayesNet},
		Dict{Symbol, Float64}, 
		Nothing
	} = nothing
	nc_coding::Int = 2
	rng = Random.Xoshiro(123)
	# results
	item_orders::Matrix{Union{Nothing, Symbol}} = fill(
		nothing, 
		(nrow(inspections), length(items))
	)
	timed_noncompliances::Matrix{Union{Nothing, Symbol}} = fill(
		nothing, 
		(nrow(inspections), length(items))
	)
	runtimes::Vector{Float64} = [] # store the per-simulation runtime
end

# ╔═╡ beb8cb79-b4ec-458e-83d1-8f30a2dce796


# ╔═╡ b3d57e9e-692a-4000-a810-eb969bb00fd1
has_results(sims::Simulations) = any(!isnothing.(sims.item_orders))

# ╔═╡ 8303c6d0-4dba-48fc-b8f7-61225d739f63
"Stores parameters and results for a single-inspection simulation run."
@kwdef struct InspectionSimulation
	sims::Simulations
	inspection_row::Int # the row in the sims dataframe corresponding to this inspection
	checked_items::Vector{Symbol} = []
	# unchecked_items::Vector{String} = deepcopy(sims.items)
	# checked_items_mask::BitVector = falses(length(sims.items))
	unchecked_items_mask::BitVector = trues(length(sims.items))
	# record noncompliances at the timestep at which they were found, else `nothing`
	# this is the data that we actually want, basically
	timed_noncompliances::Vector{Union{Nothing, Symbol}} = []
end

# ╔═╡ 136943dc-2d78-447c-9cd0-26434155033e
"Get the noncompliances without `nothing`s (since the base representation does contain them). Made this the way to access it so as not to double-store information leading to possible mismatch."
function noncompliances(inspection_sim::InspectionSimulation)
	ncs = setdiff(inspection_sim.timed_concompliances, [nothing])
	T = typeof(first(ncs))
	return T.(ncs)
end

# ╔═╡ d61016a8-24d2-4287-8ffd-dcae8298b7f3
function checked_items(inspection_sim::InspectionSimulation)
	return inspection_sim.checked_items
	# return inspection_sim.sims.items[inspection_sim.checked_items_mask]
end

# ╔═╡ 2fa6ef5b-c028-4f57-9f8b-8c6f49b411b4
function unchecked_items(inspection_sim::InspectionSimulation)
	return inspection_sim.sims.items[inspection_sim.unchecked_items_mask]
end

# ╔═╡ c9021c8a-f209-4a00-b40d-e5b2d552cd93
function get_inspection(inspection_sim::InspectionSimulation)
	return @view inspection_sim.sims.inspections[inspection_sim.inspection_row, :]
end

# ╔═╡ b9ecd535-bb6f-4318-afc3-65b1f24e7f6e
"Remove item from unchecked and add to checked"
function update_checked_unchecked!(inspection_sim::InspectionSimulation, item)
	index = findfirst(==(item), inspection_sim.sims.items)
	inspection_sim.unchecked_items_mask[index] = false
	# inspection_sim.checked_items_mask[index] = true
	push!(inspection_sim.checked_items, item)
	return nothing
end

# ╔═╡ 718d97d0-fa32-4ca6-ab00-d85296acf049
function inspect_item!(
	inspection_sim::InspectionSimulation,
	item::Symbol;
	forced_outcome::Union{Nothing, Bool} = nothing,
)
	sims = inspection_sim.sims
	inspection = sims.inspections[inspection_sim.inspection_row, :]
	
	# Check it and record whether it's noncompliant
	if forced_outcome !== nothing
		noncompliant = forced_outcome
	else
		noncompliant = inspection[item] == sims.nc_coding
	end

	# Add it to noncompliances if noncompliant
	if noncompliant
		push!(inspection_sim.timed_noncompliances, item)
	else
		push!(inspection_sim.timed_noncompliances, nothing)
	end

	# Add to checked items and remove from unchecked
	update_checked_unchecked!(inspection_sim, item)
end

# ╔═╡ 90e311d6-816d-4950-9eb5-572ce5775e42
function simulate_inspection!(
	sims::Simulations, 
	inspection_row::Int,
)
	inspection_sim = InspectionSimulation(
		sims = sims,
		inspection_row = inspection_row
	)
	inspection = get_inspection(inspection_sim)
	
	i = 1
	while !sims.stopping_rule(inspection_sim)
		item = sims.next_item(inspection_sim)
		inspect_item!(inspection_sim, item)

		# prevent infinite loop just to be sure
		i += 1
		if i > length(sims.items)
			break
		end
	end
	return inspection_sim
end

# ╔═╡ aacf6ea7-f537-4c13-a9e7-82450d6151d8
function rpad(v::AbstractVector, n, value=nothing)
	return vcat(v, repeat([value], n - length(v)))
end

# ╔═╡ 826aa058-394f-4379-938d-5774823a9625
rpad([1,2,3], 6)

# ╔═╡ ebe4e0a1-d7d7-44d8-aaad-d7faf2bb86f1
function simulate_many_inspections!(
	sims::Simulations, # settings for the simulations
)
	n_items = length(sims.items)
	@progress name="Simulating..." for i_row in 1:nrow(sims.inspections)
		simulation_timed = @timed simulate_inspection!(sims, i_row)
		simulation = simulation_timed.value
		push!(sims.runtimes, simulation_timed.time)
		item_order = rpad(checked_items(simulation), n_items)
		timed_noncompliances = rpad(simulation.timed_noncompliances, n_items)
		sims.item_orders[i_row, :] = item_order
		sims.timed_noncompliances[i_row, :] = timed_noncompliances
	end
	return sims
end

# ╔═╡ 24abce8c-16c1-4d3f-9e8d-f4e1aff38b1d
md"#### Next item policies"

# ╔═╡ cc81eb9b-c7e5-4e62-866c-0735664b182f
"Just pick a random item we haven't checked yet"
function next_item_random(inspection_sim::InspectionSimulation)
	rng = inspection_sim.sims.rng
	return Random.rand(rng, unchecked_items(inspection_sim))
end

# ╔═╡ c2df62bd-6b4e-4670-954d-75338cf36725
next_item_fixed_approximation(γ::Real) = x -> next_item_fixed_approximation(x, γ)

# ╔═╡ 4d802b5d-a888-496e-9082-0d10ea2c4d43
# This implementation gets the marginal probabilities from a dictionary
# in the paper this is fix P(⋅|oₜ), where that distribution has to be 
# supplied as a dictionary.
function get_prob(
	items_to_prob_noncompliance::AbstractDict{Symbol, <:Real},
	inspection_sim::InspectionSimulation,
	item::Symbol, # item to get probability of
)
	return items_to_prob_noncompliance[Symbol(item)]
end

# ╔═╡ a8682099-52eb-4636-a980-d7eed18e3489
"Generate the Dict of probabilities required for `next_item_marginal`"
function get_marginal_probs(df::DataFrame; value = 2)
	return Dict(
		Symbol(item) => sum(df[!, item] .== value) / nrow(df) 
		for item in names(df)
		if all(isnumeric.(collect(string(item)))) # don't take the probabilities if it's not a check item!
	)
end

# ╔═╡ fb6f137c-8423-470c-831a-f5b5ce45ec77
function get_prob(
	bn::DiscreteBayesNet,
	inspection_sim::InspectionSimulation,
	item::Symbol,
)
	checked = checked_items(inspection_sim)
	info = inspection_sim.sims.info
	inspection = get_inspection(inspection_sim)
	assignment = Assignment(elem => inspection[elem] for elem in vcat(info, checked))
	return infer(bn, item, evidence = assignment)[2]
end

# ╔═╡ a4f2abeb-4179-47bf-9fef-e4b94a15169c
function get_prob(
	bns::AbstractDict{Symbol, DiscreteBayesNet},
	inspection_sim::InspectionSimulation,
	item::Symbol,
)
	checked = checked_items(inspection_sim)
	info = inspection_sim.sims.info
	inspection = get_inspection(inspection_sim)
	assignment = Assignment(elem => inspection[elem] for elem in vcat(info, checked))
	probs = infer(bns[item], item, evidence = assignment)[2]
end

# ╔═╡ 5437ea31-f4b7-4a8c-aa4b-26268f6620b1
"Return the yet unchecked item with highest (marginal or conditional) probability of non-compliance. Dispatches on the model type to get a concrete implementation of how to get the probabilities for that specific model type."
function next_item_myopic(inspection_sim::InspectionSimulation)
	unchecked = unchecked_items(inspection_sim)
	probs = [
		get_prob(inspection_sim.sims.model, inspection_sim, item)
		for item in unchecked
	]
	max_prob_item = unchecked[argmax(probs)]
	return max_prob_item
end

# ╔═╡ 82094b8d-9832-4857-a008-5f08a67a99c7
"Return the state value of the current state under the fixed policy that doesn't update anymore"
function fixed_state_value(
    inspection_sim::InspectionSimulation,
    # item::Symbol,
    discounting_rate,
)
	γ = discounting_rate
    # hypothetical state after selecting candidate_item

	if isempty(unchecked_items(inspection_sim))
		return 0
	end
    remaining_probs = [
		get_prob(inspection_sim.sims.model, inspection_sim, item)
		for item in unchecked_items(inspection_sim)
	]

	# sort descending
    sort!(remaining_probs, rev=true)

	# return the dot product, or sum of elementwise products
    return sum(
        remaining_probs
        .* (γ .^ (0:length(remaining_probs)-1))
    )
end

# ╔═╡ af39a002-5987-4ad2-8553-5c5d1bc56e41
"Return the state-action value of inspecting `item`, following the policy of choosing the action with the best one-step then fixed-policy value."
function one_step_then_fixed_state_action_value(
	inspection_sim::InspectionSimulation,
	discounting_rate::Real,
	item::Symbol,
)
	γ = discounting_rate
	@assert 0 ≤ γ ≤ 1

	action_value = 0
	
	noncompliance_prob = get_prob(
		inspection_sim.sims.model,
		inspection_sim,
		item
	)
	for (value, prob) in zip(
		(false, true), 
		(1-noncompliance_prob, noncompliance_prob)
	)
		# Create a copy of this inspection simulation to apply the hypothetical action to
		inspection_sim_candidate = deepcopy(inspection_sim)
		# Pretend we found a (non)-compliance
		inspect_item!(
			inspection_sim_candidate,
			item; 
			forced_outcome = value
		)
		action_value += prob * (
			value + γ * fixed_state_value(inspection_sim_candidate, γ)
		)
	end
	return action_value
end

# ╔═╡ 8db04bf8-35d0-42d4-b96c-70c17dec9d11
function next_item_fixed_approximation(
	inspection_sim::InspectionSimulation,
	discounting_rate::Real,
)
	γ = discounting_rate
	@assert 0 ≤ γ ≤ 1
	unchecked = unchecked_items(inspection_sim)
	action_values = [
		one_step_then_fixed_state_action_value(
			inspection_sim, 
			γ, 
			next_item_candidate
		)
		for next_item_candidate in unchecked
	]
	# TODO break ties arbitrarily?
	return unchecked[argmax(action_values)]
end

# ╔═╡ 470bd3cf-35b6-4ca9-a823-e24ab1fffe48
md"##### Todo policies
- implement Naive Bayes
  - with Priors?
- implement BN
  - with Priors?
- implement clever thing with expected value"

# ╔═╡ 9fba35ed-5f8b-4d27-adb8-46038a196312
md"#### Stopping rules"

# ╔═╡ 72d79293-0e1e-46e4-b257-68a9e3bc37fd
function exhaustive_stopping_rule(inspection_sim::InspectionSimulation)
	# maybe one less allocation: 
	# return sum(inspection_sim.unchecked_items_mask) == 0
	return isempty(unchecked_items(inspection_sim))
end

# ╔═╡ ff8c6f8b-7f07-4f36-acb4-c9cb5bcdaf27
"Given an integer `k`, return a function that implements a stopping rule that returns `true` iff `length(checked_items(...)) ≥ k`

Example:
`k_items_stopping_rule(4)(inspection_sim)`
returns `true` iff 4 or more items have been checked in `inspection_sim`"
function k_items_stopping_rule(k::Integer)
	function checked_k_or_more(inspection_sim::InspectionSimulation)
		return length(checked_items(inspection_sim)) ≥ k
	end
	return checked_k_or_more
end

# ╔═╡ 2e4f487a-ab26-4ea7-bb41-0e6437800cb5
md"#### Testing the simulations"

# ╔═╡ 55ab2904-d913-459b-894b-f6b85d996652
md"## Running simulations"

# ╔═╡ 2f78ba96-e4d0-4114-9464-24b889f8e71c
item_numbers = Symbol.(collect(1:14))

# ╔═╡ 736a0e08-bd26-47ca-86b9-d964102b874c
# gammas = [0.25, 0.5, 0.75, 0.8, 0.85, 0.9, 0.95]
gammas = [0.9, 0.75, 0.95, 0.5, 0.85, 0.8]

# ╔═╡ e19a04aa-055e-4420-85f6-4661d89fcdba
non_amenable_policies = OrderedDict("myopic" => next_item_myopic)

# ╔═╡ 620c4c3b-4e12-4237-8107-ca46d0a2a0eb
# policies amenable to one-step lookahead
amenable_policies = OrderedDict(zip(
	["one-step(γ=$γ)" for γ in gammas],
	[next_item_fixed_approximation(γ) for γ in gammas]
))

# ╔═╡ 514e776a-656f-4ce8-8f12-aa936b93d6a4
policies = OrderedDict(zip(
	vcat(
		["random"],
		collect(keys(non_amenable_policies)),
		collect(keys(amenable_policies)),
	),
	vcat(
		[next_item_random],
		collect(values(non_amenable_policies)),
		collect(values(amenable_policies))
	)
));

# ╔═╡ 3084200d-33a6-47da-bced-bdf5f40fc8ab
# ╠═╡ disabled = true
#=╠═╡
total_results = run_all_simulations(dev);
  ╠═╡ =#

# ╔═╡ afdc9d28-9b4d-4c80-bbae-24bf36e51bb9
#=╠═╡
for (model_name, results) in pairs(total_results)
	println(model_name)
	println(mean_catching_time(results))
end
  ╠═╡ =#

# ╔═╡ 5e798930-f1b0-45a4-975f-fdbe7340b215
#=╠═╡
first(values(total_results)).runtimes
  ╠═╡ =#

# ╔═╡ 2fb338bc-6e6d-4152-baa9-fb5744f863ac
# ╠═╡ disabled = true
#=╠═╡
total_test_set_results = run_all_simulations(test);
  ╠═╡ =#

# ╔═╡ b8301e69-1a6d-4a29-bd09-94f94f31188d
#=╠═╡
for (model_name, results) in pairs(total_test_set_results)
	println(model_name)
	println(mean_catching_time(results))
end
  ╠═╡ =#

# ╔═╡ 2d66bcbc-7d61-4af8-ba34-dd3b7c762c12
@timed sum(1:10)

# ╔═╡ 9a014e33-5a3c-4fc3-9abd-133786181a84
readdir("test_results")

# ╔═╡ e8f630ef-d0c2-40ad-9cee-47e7f6ebf523
md"""## Visualising results

For the case of no stopping (k really isn't interesting I think) I should implement.
- A distribution plot over the time it takes to find all non-compliances
  - note that this is naively a negative exponential distribution or whatever it was

"""

# ╔═╡ 2ccd1862-1f13-4a8e-9b74-077e4255a5c7
occursin("__NB", "one-step(γ=0.75)__NB.ser")

# ╔═╡ aca25ac3-423f-48c5-87d3-ef6430258b34
function get_names_and_gammas(results::AbstractDict, must_include::AbstractString)
	names_and_gammas = [
		(
			name, 
			try
				parse(Float64, strip(join(collect(name)[12:15]), [')']))
			catch
				0
			end
		) for name in keys(results)
		if occursin(must_include, name)# && occursin("γ", name)
	]
	return (
		names = first.(names_and_gammas),
		gammas = last.(names_and_gammas)
	)
end

# ╔═╡ 04179531-909d-4340-9b83-b9cbda9ceeb0


# ╔═╡ 0d9a1093-91a9-456f-b0fb-7b54eaeda7de
results_theme = Theme(
	Axis = (
		topspinecolor = (:lightgray, 0),
		bottomspinecolor = (:lightgray, 0),
		# leftspinecolor = :gray,
		# rightspinecolor = :gray,
		xtickcolor = :lightgray,
		# ytickcolor = :gray,
	)
)

# ╔═╡ c73aaa5b-7c72-4bfe-bb65-d7f0be225436
md"### Policy trajectories"

# ╔═╡ 204aa54c-94d6-4ab6-a27f-563899852aee
gray_spines_theme = Theme(
	Axis = (
		topspinecolor = :gray,
		bottomspinecolor = :gray,
		leftspinecolor = :gray,
		rightspinecolor = :gray,
		xtickcolor = :gray,
		ytickcolor = :gray,
	)
)

# ╔═╡ 813a6350-0257-4d52-884b-2ba80055bc44
"Ridgeline plot. Matrix `vars` is expected to have variables along the columns."
function ridgelines!(
	ax::Axis,
	vars::AbstractMatrix{<:Real},
	args...;
	# boundary=nothing,
	density_scaling = 1, 
	tightness = 0.25, 
	kwargs...
)
	for (j, col) in reverse(collect(enumerate(eachcol(vars))))
		# if boundary ≢ nothing
		if haskey(kwargs, :boundary)
			kd = kde([elem for elem in col if !isnan(elem)]; boundary = kwargs[:boundary])
		else
			kd = kde([elem for elem in col if !isnan(elem)])
		end
		xs = kd.x
		densities = j .+ (density_scaling * kd.density)
		lines!(ax, xs, densities)
		band!(ax, xs, j, densities)
	end
	return ax
end

# ╔═╡ aa37a39b-c5ee-44a8-ba83-a85b2c87e79f
function ridgelines!(
	ax::Axis, 
	vars::AbstractVector{<:AbstractVector{<:Real}}, 
	args...;
	kwargs...
)
	n = maximum(length.(vars))
	padded_vars = [rpad(var, n, NaN) for var in vars]
	var_mat = hcat(padded_vars...)
	return ridgelines!(ax, var_mat, args...; kwargs...)
end

# ╔═╡ fc1adcca-7efc-4a1d-8cc1-ade01bb55d55
begin
	"""my specific implementation of mapping items to numbers, which just relies on converting a Symbol("13") to the Int `13` by reading the string. This breaks if the names ever change, of course."""
	function my_item_number(item::Symbol)
		result = tryparse(Int, string(item))
		if result === nothing
			return NaN
		else
			return result
		end
	end
	my_item_number(item::Nothing) = NaN
end

# ╔═╡ ee5dbea4-271b-48aa-a9a1-eac24017ac0c
function noncompliance_scatter_matrices(sims::Simulations; item_number = my_item_number)
	item_numbers = item_number.(sims.items)
	mat = item_number.(sims.timed_noncompliances)
	sizes = [
		sum(mat[:, j_timestep] .== i_item) 
		for i_item in item_numbers, 
		j_timestep in item_numbers
	]
	y_positions = permutedims(hcat([
		[(elem ≥ 1 ? i : NaN) for elem in row]
		for (i, row) in enumerate(eachrow(sizes))
	]...))
	return (sizes = sizes, y_positions = y_positions)
end

# ╔═╡ 85a6b212-44f1-406a-9d18-084285cd70ef
"Serialize only the results of a simulations object. Serializing a function breaks the deseralization because a function is tied to a specific session."
function serialize_sims(filename::AbstractString, sims::Simulations)
	# serialize a NamedTuple `data` instead, which contains all but the functions
	data = (
		inspections = sims.inspections,
		items = sims.items,
		info = sims.info,
		# don't serialize the next_item function!
		# don't serialize the stopping_rule function!
		model = sims.model,
		nc_coding = sims.nc_coding,
		rng = sims.rng,
		item_orders = sims.item_orders,
		timed_noncompliances = sims.timed_noncompliances,
		runtimes = sims.runtimes,
	)
	Serialization.serialize(filename, data)
	return sims
end

# ╔═╡ d96fdcef-ba2d-4914-9617-fae5f44d0acb
function deserialize_sims(filename::AbstractString)
	data = Serialization.deserialize(filename)
	return Simulations(
		inspections = data.inspections,
		items = data.items,
		info = data.info,
		# arbitrarily we just give back the identity function
		next_item = identity,
		stopping_rule = identity,
		model = data.model,
		nc_coding = data.nc_coding,
		rng = data.rng,
		item_orders = data.item_orders,
		timed_noncompliances = data.timed_noncompliances,
		runtimes = data.runtimes,
	)
end

# ╔═╡ 9613ed78-53ea-493e-84ca-1c2816dfeea5
function deserialize_results(; dir)
	sims_results = OrderedDict()
	for filename in readdir(dir)
		sims = deserialize_sims("$(dir)/$(filename)")
		sims_results[filename] = sims
	end
	return sims_results
end

# ╔═╡ 5f86d347-91b1-4704-be1e-fccee28c215b
dev_results = deserialize_results(dir="dev_results");

# ╔═╡ c9340b67-b10e-42c6-a00e-b3d5fd33bdc0
NB_dev_results_sorted = get_names_and_gammas(dev_results, "__NB")

# ╔═╡ 7ef37953-3e03-449a-b468-2e89d45482ba
BN_dev_results_sorted = get_names_and_gammas(dev_results, "__BN")

# ╔═╡ 5312c91e-c30d-4e45-b24e-8e4cee3718f0
test_results = deserialize_results(dir="test_results_acer");

# ╔═╡ 89a672f9-78f6-4785-a774-ee947b149f40
Serialization.deserialize("nb_dev_onestep_sims_gamma_0_8.ser")

# ╔═╡ 8f9a262f-813e-403c-bdc5-cbfd2bbfbda0
keys(test_results)

# ╔═╡ 7ee2dec3-4500-4200-9b82-635b85f7043e
Serialization.serialize("bn_unlimited_dev_onestep_sims_gamma_0_8.ser", bn_unlimited_dev_onestep_sims)

# ╔═╡ 181b16d6-ffcf-4a39-8748-f21efb06078e
begin
	# function dropnothing(A::AbstractArray{Union{Nothing, T}}) where {T}
	# 	return T[elem for elem in A if !isnothing(elem)]
	# end
	# dropnothing(A::AbstractArray{T}) where T = A
	
	dropnothing(A::AbstractArray) = filter(!isnothing, A)
end

# ╔═╡ dd59b858-48f7-4aca-b64c-da727de7db0e
Union{Nothing, Int} <: Union{Nothing}

# ╔═╡ 4aeb9e73-0fd4-4553-8b5c-b312bdd3f915
filter(!isnothing, [1,2, nothing, 4])

# ╔═╡ f007a12d-9e24-463b-9b1f-ec20eb502bb8
"Return a Dict that maps each check item to a vector of timesteps when it was asked. (So that we can plot the distribution.)"
function item_to_time_checked(
	sims::Simulations; 
	item_number::Function=my_item_number,
)
	return item_to_time_checked(
		sims.item_orders,
		sims.items; 
		item_number=item_number
	)
	
	# item_numbers = item_number.(sims.items)
	# mat = item_number.(sims.item_orders)
	# @show mat[1:10, 1:10]
	# dict = Dict(
	# 	item => dropnothing([
	# 		findfirst(==(item_number(item)), row) for row in eachrow(mat)
	# 	])
	# 	for item in sims.items
	# )
	# return dict
end

# ╔═╡ e4bc74d0-d908-4603-9283-0b02f324720d
function item_to_time_checked(
	item_orders::Union{
		AbstractMatrix{Symbol},
		AbstractMatrix{Union{Symbol, Nothing}}
	},
	items;
	item_number::Function=my_item_number
)
	item_numbers = item_number.(items)
	mat = item_number.(item_orders)
	dict = Dict(
		item => Int.(dropnothing([
			findfirst(==(item_number(item)), row) for row in eachrow(mat)
		]))
		for item in items
	)
	return dict
end

# ╔═╡ 18ddfb6a-73e2-4878-9fbf-e7a237072892
function item_to_noncompliance_found_time(
	sims::Simulations; 
	item_number::Function=my_item_number,
)
	return item_to_time_checked(
		sims.timed_noncompliances,
		sims.items; 
		item_number=item_number
	)
end

# ╔═╡ 2106797d-209a-42fd-beb4-352656d4e611
function expected_catching_time(sims::Simulations)
	catch_times = item_to_noncompliance_found_time(sims)
	n = sum(length.(values(catch_times)))
	P_is_item_i_given_nc = Dict(
		item => length(catch_times[item]) / n
		for item in sims.items
	)
	return sum([
		P_is_item_i_given_nc[item] * mean(catch_times[item])
		for item in sims.items
	])
end

# ╔═╡ 4675d9c5-2496-4004-bd97-ad29cee63cd1
function mean_catching_time(sims::Simulations)
	catch_times = vcat(values(item_to_noncompliance_found_time(sims))...)
	return mean(catch_times)
end

# ╔═╡ 85d4e04c-b02f-45f5-ab1c-0bead6ed196a
[(name, mean_catching_time(test_results[name])) for name in keys(test_results)|>collect]

# ╔═╡ 8f44cbd6-c039-4038-a07e-26d2fde1882e
mean_catching_time(dev_results["myopic__BN-unlimited.ser"])

# ╔═╡ f66ee724-a2b6-4070-9da9-b3e69dfeae3f
let
	fig = Figure()
	ax = Axis(fig[1,1]; xlabel = "Discounting rate γ", ylabel = "Mean catching time")
	NB_dev_names, NB_dev_gammas = get_names_and_gammas(dev_results, "__NB")
	scatterlines!(
		NB_dev_gammas,
		[mean_catching_time(dev_results[name]) for name in NB_dev_names];
		label = "NB"
	)
	BN_dev_names, BN_dev_gammas = get_names_and_gammas(dev_results, "__BN")
	scatterlines!(
		BN_dev_gammas,
		[mean_catching_time(dev_results[name]) for name in BN_dev_names],
		label = "BN"
	)
	axislegend(ax)
	fig
end

# ╔═╡ bfdf6b9d-b2ff-4392-8fc6-d5647aff1b22
with_theme(results_theme) do
	fig = Figure()
	ax = Axis(
		fig[1,1]; 
		xlabel = "Discounting rate γ",
		ylabel = "Mean catching time, in timesteps",
		xticks = 0:0.1:1
	)
	NB_test_names, NB_test_gammas = get_names_and_gammas(test_results, "__NB")
	
	BN_test_names, BN_test_gammas = get_names_and_gammas(test_results, "__BN")
	scatterlines!(
		BN_test_gammas,
		[mean_catching_time(test_results[name]) for name in BN_test_names],
		label = "Bayesian network"
	)
	scatterlines!(
		NB_test_gammas,
		[mean_catching_time(test_results[name]) for name in NB_test_names];
		label = "Naive Bayes"
	)
	@show [mean_catching_time(test_results[name]) for name in NB_test_names]
	@show [mean_catching_time(test_results[name]) for name in BN_test_names]
	axislegend(ax)
	xlims!(ax, -0.05, 1.05)
	# ylims!(ax, 0, 5.3)
	Makie.save("paper/img/gamma_results.png", fig; px_per_unit=10)
	fig
end

# ╔═╡ 72d66544-ba86-4373-ba2f-600fb697d336
function catching_times(sims::Simulations)
	return vcat(values(item_to_noncompliance_found_time(sims))...)
end

# ╔═╡ 888a0b92-932a-4519-aca3-4b088d2dadd1
md"### Non-greedy target?"

# ╔═╡ 601b50c3-ff05-493e-8b8a-022d2574673b
function expected_value(
	bn::BayesNet, 
	var::Symbol;
	recode_one_to_zero::Bool=true,
	evidence::Assignment = Assignment(),
)
	levs = levels(table(bn, var).potential[!, var])
	probs = infer(bn, var; evidence = evidence).potential
	return sum(prob * (level - recode_one_to_zero) for (prob, level) in zip(probs, levs))
end

# ╔═╡ d5205459-5eeb-48d3-a60c-60c442f23ef6
parentmodule(levels) |> parentmodule |> parentmodule

# ╔═╡ 62b1a014-67b5-4733-adb9-b13876043dd6
function levels_bn(bn::BayesNet, var::Symbol)
	return levels(table(bn, var).potential[!, var])
end

# ╔═╡ 7322516a-8c85-423d-ae0a-addb039f9c23
let 
	d = Dict(1 => 2, 3 => 4)
end

# ╔═╡ 79c74f4f-2c2a-4141-8686-cd6c526239db
setdiff(1:10, [2,3], [6,7])

# ╔═╡ abc9663a-8ebd-44cf-bc0e-15a2b2ffcae6
md"### Industries plot"

# ╔═╡ b1cdba7a-f925-42a3-93cc-fa3c974c2976
industries = unique(final_selection_df.IndustryMainAreaCode)

# ╔═╡ cfb524f9-d7f0-476f-b537-42844971022b
industry_letter_to_index = Dict(id => index for (index, id) in enumerate(industries))

# ╔═╡ 8cc8af5c-4cca-438c-88ca-2f248d60e5d8
n_inspections_per_industry_training_set = let
	counts = zeros(Int, length(industries))
	for row in eachrow(final_selection_df[train_rows, :])
		counts[industry_letter_to_index[row.IndustryMainAreaCode]] += 1
	end
	counts
end

# ╔═╡ b66ce232-45bf-434f-a3cb-ca4c695cab8b
"This is quite inefficient but we only need to do it once"
function discretize_industry(letter)
	order = sortperm(n_inspections_per_industry_training_set, rev=true)
	sorted_industry_letters = industries[order]
	return min(
		findfirst(==(letter), sorted_industry_letters),
		5
	)
end

# ╔═╡ 102a5b83-96b8-4715-8804-f61c745994a4
discretize_industry.(["G", "C", "K"])

# ╔═╡ d64e55dc-bb04-42a3-a3cc-c3072c196838
# We need to recode a bit: BayesNets expects values to be coded as integers ≥ 1
# So we code compliant = 1, non-compliant = 2
bn_data = let
	df = final_selection_df[:, relevant_columns]
	for j in 1:ncol(df)
		if eltype(df[!, j]) <: Bool
			df[!, j] = Int.(df[!, j]) .+ 1
		end
	end
	df.IndustryMainAreaCode = discretize_industry.(df.IndustryMainAreaCode)
	df
end

# ╔═╡ 5342b260-46d0-4158-a1e5-dbf7608c3bd6
begin
	train = bn_data[train_rows, :]
	dev = bn_data[dev_rows, :]
	test = bn_data[test_rows, :]
end;

# ╔═╡ 8926468c-bc45-43dc-b15f-37c31d2d087f
bn_2pars = fit(
	DiscreteBayesNet,
	train,
	GreedyHillClimbing(
		ScoreComponentCache(train),
		max_n_parents=2,
		prior=UniformPrior(),
	)
)

# ╔═╡ 8a3c5790-c59a-41e3-8ef8-350e8fd68f50
# In practice it learns no more than 4 parents
bn_unlimited = fit(
	DiscreteBayesNet,
	train,
	GreedyHillClimbing(
		ScoreComponentCache(train),
		max_n_parents=6,
		prior=UniformPrior(),
	)
)

# ╔═╡ 6665202f-f276-463f-af17-2d243d03fb05
# P(8=noncompliant | industry=1, 5=nc, 1=c)
infer(bn_unlimited, Symbol(8); evidence = Assignment(:IndustryMainAreaCode => 1,Symbol(5) => 2, Symbol(10) => 1))[2]

# ╔═╡ 735619ed-0711-4957-b365-9cac096cb44e
infer(bn_unlimited, Symbol("2"); evidence = Assignment(Symbol("3") => 2))

# ╔═╡ a8e34809-01d0-4bae-81c5-f2689996b27b
expected_value(bn_unlimited, Symbol("2"); evidence = Assignment(Symbol("3") => 2))

# ╔═╡ f060891e-33b4-471f-98ea-8f2537feb640
infer(bn_unlimited, Symbol("2"); evidence = Assignment(Symbol("3") => 2))

# ╔═╡ e0ce43e2-fb93-4479-a39b-5c5427c9f5d9
expected_value(bn_unlimited, Symbol("2"); evidence = Assignment(Symbol("3") => 2))

# ╔═╡ 0fa3610a-ace4-438a-ba3e-84a6d02d4d69
bn_unlimited |> typeof |> fieldnames

# ╔═╡ 5a4c515a-d232-4909-8b96-657f7934ccea
let
	vars = Symbol.(1:14)
	evidence = 	Assignment(Symbol("3") => 2, Symbol("5") => 1)
	rest = setdiff(Symbol.(1:14), keys(evidence))
	exp_vals = []
	for var in rest
		new_rest = setdiff(rest, [var])
		inference_table = infer(bn_unlimited, var; evidence=evidence)
		probs = inference_table.potential
		levs = levels_bn(bn_unlimited, var)
		total = 0
		for (var_val, val_prob) in zip(levs, probs)
			new_evidence = Assignment(vcat(
				collect(pairs(evidence)),
				[var => var_val]
			))
			total += (1 - var_val) + val_prob * sum([
				expected_value(bn_unlimited, rest_var;  evidence=new_evidence)
				for rest_var in new_rest
			])
		end
		@show var total
	end
end

# ╔═╡ ab0e10a8-34a8-4cc5-80c7-1c44610074d2
# Example naive Bayes network
begin
	edges = Tuple(
		Symbol("1") => var for var in Symbol.(names(train)) 
		if var ≠ Symbol("1")
	)
	# to use a prior I'd have to do manual per-node fitting
	fit(DiscreteBayesNet, train, edges)
end

# ╔═╡ 0752aa3a-b1df-41d3-8c5d-9fc2b21c51c3
"Given a vector of `targets` and `data` to learn from, return a `Dict` of naive Bayes models modelling each target."
function get_NB_models(
	targets::AbstractVector{Symbol}, 
	data::DataFrame,
)
	vars = Symbol.(names(data))
	@assert targets ⊆ vars
	models = Dict{Symbol, DiscreteBayesNet}()
	for target in targets
		edges = Tuple(
			target => var for var in vars 
			if var ≠ target
		)
		models[target] = fit(DiscreteBayesNet, train, edges)
	end
	return models
end

# ╔═╡ 477e5c2a-0e10-40d6-8c1a-8aeea7cc5cc1
# find a suitable row that actually has some noncompliances
findfirst(row -> (sum(collect(row[2:end]) .== 2) > 4), eachrow(dev))

# ╔═╡ 7de518ac-f27a-4046-8b60-15edd0a45639
dev[2, :]

# ╔═╡ 5e6511a3-0bfa-43de-b1d2-3019dcd9238c
begin
	example_sims = Simulations(
		inspections = dev,
		info = [:IndustryMainAreaCode],
		items = Symbol.(collect(1:14)),
		next_item = next_item_random,
		stopping_rule = k_items_stopping_rule(8),
	)
	example_inspection_sim = InspectionSimulation(sims = example_sims, inspection_row = 2)
end

# ╔═╡ 377f0385-8e08-49ce-a40a-3e3850ef5219
# Returns the same sequence of random items each time! (for the same overall sims)
let
	sims = Simulations(
		inspections = dev,
		 info = [:IndustryMainAreaCode],
		 items = Symbol.(collect(1:14)),
		 next_item = next_item_random,
		 stopping_rule = k_items_stopping_rule(8),
	 )
	inspection_sim = InspectionSimulation(sims = sims, inspection_row = 9)
	for i in 1:10
		@show example_sims.next_item(inspection_sim)
	end
end

# ╔═╡ 8d26a95a-6d19-4227-961d-750e1bcc0dec
let
	 sims = Simulations(
		 inspections = dev,
		 info = [:IndustryMainAreaCode],
		 items = Symbol.(collect(1:14)),
		 next_item = next_item_random,
		 stopping_rule = k_items_stopping_rule(10),
	 )
	inspection_sim = InspectionSimulation(sims = sims, inspection_row = 2)
	simulate_inspection!(sims, 2)
end

# ╔═╡ 9724852d-ffc2-43b7-84d8-7f2183f29c1b
let
	 sims = Simulations(
		 inspections = dev[1:100, :],
		 info = [:IndustryMainAreaCode],
		 items = Symbol.(collect(1:14)),
		 next_item = next_item_random,
		 stopping_rule = k_items_stopping_rule(13),
	 )
	# inspection_sim = InspectionSimulation(sims = sims, insp)
	simulate_many_inspections!(sims)
end

# ╔═╡ a1f81875-99f8-4676-bf2a-e8ee0cea988f
let
	 sims = Simulations(
		 inspections = dev[1:100, :],
		 info = [:IndustryMainAreaCode],
		 items = Symbol.(collect(1:14)),
		 next_item = next_item_myopic,
		 stopping_rule = k_items_stopping_rule(10),
		 model = get_marginal_probs(train)
	 )
	# inspection_sim = InspectionSimulation(sims = sims)
	simulate_many_inspections!(sims)
end

# ╔═╡ 27f48362-65cc-4136-be6e-fc5b91e91b3e
let
	 sims = Simulations(
		 inspections = dev[1:10, :],
		 info = [:IndustryMainAreaCode],
		 items = Symbol.(collect(1:14)),
		 next_item = next_item_myopic,
		 stopping_rule = exhaustive_stopping_rule,
		 model = bn_unlimited,
	 )
	simulate_many_inspections!(sims)
end

# ╔═╡ ec3a901f-9271-4d40-80ab-dbf1c521f657
NB_models = get_NB_models(item_numbers, train)

# ╔═╡ ea3645cd-688a-45d8-975f-77e691b0e8cd
Base.summarysize(NB_models)

# ╔═╡ ee3292ee-acb8-46d0-af08-0dc42456666e
amenable_models = OrderedDict(zip(
	[
		"NB", 
		# "BN-2-parents",
		"BN-unlimited",
	],
	[
		NB_models,
		# bn_2pars, 
		bn_unlimited,
	]
));

# ╔═╡ 2ec1a69f-f807-4fc1-b7b6-09a36268d0c7
experimental_settings = OrderedDict(
	zip(
		vcat(
			[("random", "")],
			Iterators.product(collect(keys(non_amenable_policies)), collect(keys(amenable_models))) |> collect |> vec,
			Iterators.product(collect(keys(amenable_policies)), collect(keys(amenable_models))) |> collect |> permutedims |> vec,
		),
		vcat(
			[(next_item_random, nothing)],
			Iterators.product(collect(values(non_amenable_policies)), collect(values(amenable_models))) |> collect |> vec,
			Iterators.product(collect(values(amenable_policies)), collect(values(amenable_models))) |> collect |> permutedims |> vec,
		)
	)
);

# ╔═╡ a8ae1f7a-0bfc-4c61-a84b-81d0d498462a
keys(experimental_settings)

# ╔═╡ a1a5367a-3721-48c9-9868-c919af800aed
function run_all_simulations(data::DataFrame; dir="simulation_results")
	results = OrderedDict()
	for pair in pairs(experimental_settings)
		(names, (policy, model)) = pair
		policy_name, model_name = names
		@show filename = "./$(dir)/$(policy_name)__$(model_name).ser"
		if @show isfile(filename)
			sims = deserialize_sims(filename)
			results[names] = sims
		else
			sims = Simulations(
				inspections = data,
				info = [:IndustryMainAreaCode],
				items = Symbol.(collect(1:14)),
				next_item = policy,
				stopping_rule = exhaustive_stopping_rule,
				model = model,
			)
			simulate_many_inspections!(sims)
			serialize_sims(filename, sims)
			results[names] = sims
		end
	end
	return results
end

# ╔═╡ a89611ba-53c5-45c2-b863-dd23388ac480
vcat(
	[("random", "")],
	Iterators.product(collect(keys(non_amenable_policies)), collect(keys(amenable_models))) |> collect |> vec,
	Iterators.product(collect(keys(amenable_policies)), collect(keys(amenable_models))) |> collect |> permutedims |> vec,
)

# ╔═╡ 5d421500-7a4f-4028-8010-862b2070f26c
Iterators.product(collect(keys(amenable_policies)), collect(keys(amenable_models))) |> collect |> vec

# ╔═╡ ea90cbb2-11e9-45f9-8932-00c3e837d95e
Iterators.product(collect(keys(non_amenable_policies)), collect(keys(amenable_models))) |> collect |> vec

# ╔═╡ fe1993b1-9f22-48bc-91c8-4859874870f3
marginal_probs_train = get_marginal_probs(train)

# ╔═╡ bc683777-fe4c-41ff-a21a-629f0466ea9b
total_dev_set_results = run_all_simulations(dev);

# ╔═╡ cc8840cd-99b7-4eda-bca7-d50b9dec4ece
for (model_name, results) in pairs(total_dev_set_results)
	println(model_name)
	println(mean_catching_time(results))
end

# ╔═╡ 66ecdb7d-0a2e-4f33-8099-34680889adcb
my_item_order = let
	marginal_probs = get_marginal_probs(train)
	sort(1:14, by = x -> marginal_probs[Symbol(x)], rev = true)
end

# ╔═╡ f0ee61c6-7c9f-419a-9228-34e950a86a86
begin
	marginal_dev_sims = Simulations(
		 # inspections = dev[1:10, :],
		 inspections = dev,
		 info = [:IndustryMainAreaCode],
		 items = Symbol.(collect(1:14)),
		 next_item = next_item_myopic,
		 stopping_rule = k_items_stopping_rule(14),
		 model = get_marginal_probs(train),
	 )
	# inspection_sim = InspectionSimulation(sims = sims)
	simulate_many_inspections!(marginal_dev_sims)
end

# ╔═╡ 77d9ff7b-a651-4e1f-9ac2-33d5778fe6a0
mean_catching_time(marginal_dev_sims)

# ╔═╡ af33d38c-5872-405d-9a03-f335635e18c8
Makie.density(catching_times(marginal_dev_sims))

# ╔═╡ b4020b49-a058-43db-9045-24312b1635aa
begin
	marginal_test_sims = Simulations(
		 # inspections = dev[1:10, :],
		 inspections = test,
		 info = [:IndustryMainAreaCode],
		 items = Symbol.(collect(1:14)),
		 next_item = next_item_myopic,
		 stopping_rule = k_items_stopping_rule(14),
		 model = get_marginal_probs(train),
	 )
	simulate_many_inspections!(marginal_test_sims)
end

# ╔═╡ 5e40f542-0469-43b2-9d76-f3bb4d3ada26
mean_catching_time(marginal_test_sims)

# ╔═╡ 465fe2e7-9395-4680-bce9-d18349e8bcd2
vcat(values(item_to_noncompliance_found_time(marginal_test_sims))...)

# ╔═╡ 7917bb97-f6f2-4ca5-8f4a-9f2a197f0388
begin
	random_dev_sims = Simulations(
		 # inspections = dev[1:10, :],
		 inspections = dev,
		 info = [:IndustryMainAreaCode],
		 items = Symbol.(collect(1:14)),
		 next_item = next_item_random,
		 stopping_rule = exhaustive_stopping_rule,
		 # model = get_marginal_probs(train)
	)
	simulate_many_inspections!(random_dev_sims)
end

# ╔═╡ 91f599ba-de2c-4d52-826d-98f4a4605590
mean_catching_time(random_dev_sims)

# ╔═╡ 9aeff062-6e90-4036-9dfa-e3b009b553c1
let
	kd = kde(catching_times(random_dev_sims))
	fig = Figure()
	ax = Axis(fig[1, 1])
	lines!(ax, kd.x, 2kd.density)
	band!(ax, kd.x, 0, 2kd.density)
	fig
	# Makie.density(catching_times(random_dev_sims))
end

# ╔═╡ 9fdf6e86-cfd3-471d-9c84-e1c3033116fc
begin
	bn_unlimited_dev_sims = Simulations(
		# inspections = dev[1:10, :],
		inspections = dev,
		info = [:IndustryMainAreaCode],
		items = Symbol.(collect(1:14)),
		next_item = next_item_myopic,
		stopping_rule = k_items_stopping_rule(14),
		model = bn_unlimited,
	)
	simulate_many_inspections!(bn_unlimited_dev_sims)
end

# ╔═╡ 44675b2d-5361-4597-b65b-7408dab03228
bn_unlimited_dev_sims.runtimes

# ╔═╡ adce8b3d-eb5d-488b-b2cf-66f4ba97b144
let mat = my_item_number.(bn_unlimited_dev_sims.item_orders)
	[findfirst(==(5), row) for row in eachrow(mat)]
end

# ╔═╡ 5cf6e16e-ee30-4160-b72e-5a571865887b
item_to_time_checked(bn_unlimited_dev_sims)

# ╔═╡ 415d0839-e7fd-4662-9b65-85139c4f480e
mean_catching_time(bn_unlimited_dev_sims)

# ╔═╡ 0b44b888-c4f1-4352-8144-f99344b3099f
catching_times(bn_unlimited_dev_sims)

# ╔═╡ c053e313-04b3-4ec5-a8c7-f81bbc98259f
Makie.density(catching_times(bn_unlimited_dev_sims))

# ╔═╡ 811d518b-ade9-4fd5-845f-6f38ababf29b
nb_dev_sims = let
	# inspections = dev[1:10, :]
	inspections = dev
	items = Symbol.(collect(1:14))
	nb_dev_sims = Simulations(
		inspections = inspections,
		# inspections = dev,
		info = [:IndustryMainAreaCode],
		items = items,
		next_item = next_item_myopic,
		stopping_rule = k_items_stopping_rule(14),
		model = get_NB_models(items, inspections),
	)
	simulate_many_inspections!(nb_dev_sims)
end

# ╔═╡ aebb880d-25ec-4afe-b0b4-ab40fbbb6b02
mean_catching_time(nb_dev_sims)

# ╔═╡ 7c56580e-5f2d-438b-b918-832d1babb7e0
let 
	fig = Figure()
	ax = Axis(fig[1,1])
	ridgelines!(
		ax, 
		[catching_times(sims) for sims in [random_dev_sims, marginal_dev_sims, nb_dev_sims, bn_unlimited_dev_sims]];
		density_scaling = 10,
		# boundary = (-0.5, 14.5),
	)
	fig
end

# ╔═╡ 5754e3b0-9d43-4920-b315-d1884ea38a64
# This is my own summary of the names so that they fit in a plot.
industry_names_short = [
	"Agriculture, forestry, fishing",
	"Mining and quarrying",
	"Manufacturing",
	"Electricity, gas, steam, AC",
	"Water supply, sewage, waste",
	"Construction",
	"Wholesale and retail",
	"Transportation and storage",
	"Accommodation and food",
	"Publishing and broadcasting",
	"Information services",
	"Financial and insurance",
	"Real estate",
	"Science, technique, professional", # What's "professional"? I guess accounting
	"Administrative and support",
	"Public administration and defence",
	"Education",
	"Health and social work",
	"Arts, sports, recreation",
	# The ununsed 3 not included
]

# ╔═╡ e36da4bf-0583-4c42-a1e5-b953f2d19923
const ORANGE, LIGHT_BLUE, GREEN, YELLOW, DARK_BLUE, RED, PINK, BLACK = ColorSchemes.okabe_ito

# ╔═╡ e22ad005-8a04-457a-87a0-9901152b7bc7
function plot_policy_trajectory(
	sims::Simulations;
	# function that maps items to state numbers
	item_number::Function,
	alpha = 0.25,
	order = 1:length(sims.items),
	theme=gray_spines_theme,
	# jitter=Normal(0, 0.5),
	jitter::Distribution = Normal(0, 0),
	rng = Random.Xoshiro(123),
)
	# function that maps items to their order number (if not NaN)
	item_to_order(item) = if item === nothing
		NaN
	else
		order[item_number(item)]
	end

	state_numbers = item_number.(sims.items)

	sizes, y_positions = noncompliance_scatter_matrices(sims)
	
	with_theme(theme) do
		# labels = industry_names_short[order]
		# vals = n_inspections_per_industry_training_set[order]
		fig = Figure(
			# size = (600, 35length(industries))
		)
		ax = Axis(
			fig[1, 1];
			yticks = (state_numbers, string.(sims.items[order])),
			ylabel = "Check item (sorted by P(noncompliant))",
			xticks = state_numbers,
			xlabel = "Timestep",
		)
		for i_row in 1:nrow(sims.inspections)
			jitter_mat = rand(rng, jitter, (length(state_numbers), 2))
			x_jitter_vec = jitter_mat[:, 1]
			y_jitter_vec = jitter_mat[:, 2]
			lines!(
				state_numbers .+ x_jitter_vec,
				item_to_order.(sims.item_orders[i_row, :]) .+ y_jitter_vec,
				color = GREEN,
				alpha = alpha,
			)
		end
		markersize_transform(n) = 4sqrt(n)
		for item in state_numbers
			scatter!(
				state_numbers,
				y_positions[item, :],
				markersize = markersize_transform.((sizes[item, :])),
				# The documentation says marker size is perceived quadratically
				color = PINK,
				alpha = 0.5,
				label = "Number of NCs",
			)
		end

		# Legend
		ns = [1, 5, 10, 25, 50]
		marker_sizes = markersize_transform.(ns)
		marker_elements = [MarkerElement(marker = :circle, color = (PINK, 0.5), markersize = ms) for ms in marker_sizes]
		Legend(fig[1, 2], marker_elements, string.(ns), "NCs found")
		
		return fig
	end
end

# ╔═╡ 75c6ddb5-a64d-48bc-b623-6443e68df4f6
plot_policy_trajectory(
	marginal_dev_sims; 
	item_number = my_item_number, 
	order = my_item_order, 
	alpha = 0.025
)

# ╔═╡ c525f898-9d9a-4806-a17e-52a5cf681801
let
	plot_policy_trajectory(random_dev_sims; item_number = my_item_number, order = my_item_order, alpha = 0.025)
end

# ╔═╡ b8f84cb1-563e-4758-932d-464b4816a31f
plot_policy_trajectory(
	bn_unlimited_dev_sims; 
	item_number = my_item_number,
	alpha = 0.025,
	order = my_item_order,
	jitter = Normal(0, 0.05),
)

# ╔═╡ 791e669c-dd73-4254-a8e7-852e913bdb13
let
	fig = plot_policy_trajectory(
		test_results["myopic__BN-unlimited.ser"]; 
		item_number = my_item_number,
		alpha = 0.025,
		order = my_item_order,
		# jitter = Uniform(-0.15, 0.15),
		jitter = Normal(0, 0.05),
		# jitter = truncated(Normal(0, 0.1), -0.15, 0.15), # truncate?
		# jitter = Normal(0, 0),
	)
	Makie.save("paper/img/myopic-bn.png", fig)
end

# ╔═╡ 9f522ca1-0db1-4dfb-972b-4a0411f76dd8
let
	fig = plot_policy_trajectory(
		test_results["one-step(γ=0.95)__BN-unlimited.ser"]; 
		item_number = my_item_number,
		alpha = 0.025,
		order = my_item_order,
		jitter = Normal(0, 0.05),
	)
	Makie.save("paper/img/95-bn.png", fig)
end

# ╔═╡ b5ec4d90-c736-4e22-b9d6-a5e518d666fc
plot_policy_trajectory(
	bn_unlimited_dev_onestep_sims; 
	item_number = my_item_number,
	alpha = 0.025,
	order = my_item_order,
	jitter = Normal(0, 0.05),
)

# ╔═╡ 23f58d39-04e9-4f5d-9374-a3ce04b71c84
plot_policy_trajectory(
	nb_dev_sims; 
	item_number = my_item_number,
	alpha = 0.025,
	order = my_item_order,
	# jitter = Uniform(-0.15, 0.15),
	jitter = Normal(0, 0.05),
	# jitter = truncated(Normal(0, 0.1), -0.15, 0.15), # truncate?
	# jitter = Normal(0, 0),
)

# ╔═╡ 134e0c12-779a-47b2-96e9-59f6c82e6bb6
function plot_checked_times(
	sims::Simulations;
	bandwidth = 0.75,
	tightness = 0.2,
	item_number=my_item_number,
)
	item_numbers = item_number.(sims.items)
	# distrs = item_to_time_checked(sims)
	distrs = item_to_noncompliance_found_time(sims)
	fig = Figure(
		# size=(400, 300),
	)
	ax = Axis(
		fig[1, 1],
		xticks = item_numbers,
		yticks = (
			range(start=1, step=tightness, length=length(sims.items)),
			string.(sims.items)
		),
	)

	
	
	for (i, item) in reverse(collect(enumerate(sims.items)))
		distr = distrs[item]
		x_jitter = rand(Normal(0, 0.15), length(distr))
		y_jitter = rand(Uniform(-0.3tightness, -0.1tightness), length(distr))
		scatter!(
			ax,
			distrs[item] .+ x_jitter,
			(
				repeat([1 - tightness + i * tightness], length(distrs[item]))
				.+ y_jitter
			),
			color = GREEN,
			markersize=5,
			alpha = 0.3
		)
	end

	ridgelines!(
		ax,
		[distrs[item] for item in sims.items];
		tightness=tightness,
		# scale_to = 0.9,
		color = (LIGHT_BLUE, 0),
		strokecolor = :black,
		# strokecolor = :white,
		# strokecolor = :lightgray,
		strokewidth = 1,
		# color = (DARK_BLUE, 0.2),
		# color = DARK_BLUE,
		# boundary = (0.0, 60.0),
		bandwidth=bandwidth,
		# alpha = 0.5,
		# alpha = 0,
	)
	
	return fig
end

# ╔═╡ 50bd0769-f522-46ad-8695-57ba676d7554
plot_checked_times(random_dev_sims; bandwidth=0.75)

# ╔═╡ b1f4e25f-d402-4f64-91a0-cb78fd1a0fcd
plot_checked_times(bn_unlimited_dev_sims; bandwidth=0.75)

# ╔═╡ 6cf25d85-ab82-4aa0-a2c2-6ec1addfd7f7
no_spines_theme = Theme(
	Axis = (
		# tickcolor = ,
        leftspinevisible = false,
        rightspinevisible = false,
        bottomspinevisible = false,
        topspinevisible = false,
		xtickcolor = :lightgray,
		ytickcolor = :lightgray,
    )
)

# ╔═╡ bde62075-2f9d-4794-8d0e-31d3dc89a03e
inspections_per_industry_plot = with_theme(no_spines_theme) do
	order = sortperm(n_inspections_per_industry_training_set)
	labels = industry_names_short[order]
	vals = n_inspections_per_industry_training_set[order]
	fig = Figure(
		# size = (600, 35length(industries))
	)
	ax = Axis(
		fig[1, 1];
		# title = "Number of inspections per industry",
		# xlabel = "Number of inspections in training set (total = $(nrow(train)))",
		yticks = (
			1:length(industries), 
			labels
		),
		xticks = (
			0:250:1000,
			string.(0:250:1000),
		),
		ygridvisible = false,
		yticksvisible = false,
	)
	xlims!(ax, 0, 750)
	flip_at = 2000
	barplot!(
		ax,
		vals;
		color = DARK_BLUE,
		bar_labels = string.(vals),
		direction = :x # make bars horizontal
	)
	Makie.save("paper/img/industry_distribution.png", fig; px_per_unit=10)
	fig
end

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
BayesNets = "ba4760a4-c768-5bed-964b-cf806dc591cb"
CSV = "336ed68f-0bac-5ca0-87d4-7b16caf5d00b"
CairoMakie = "13f3f980-e62b-5c42-98c6-ff1f3baf88f0"
ColorSchemes = "35d6a980-a343-548e-a6ea-1d62b119f2f4"
DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
Distributions = "31c24e10-a181-5473-b8eb-7969acd0382f"
KernelDensity = "5ab0869b-81aa-558d-bb23-cbf5423bbe9b"
OrderedCollections = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
PlutoUI = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
ProgressLogging = "33c8b6b6-d38a-422a-b730-caa89a2f386c"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
Serialization = "9e88b42a-f829-5b0c-bbe9-9e923198166b"
SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
TikzGraphs = "b4f28e30-c73f-5eaf-a395-8a9db949a742"
TikzPictures = "37f6aa50-8035-52d0-81c2-5a1d08754b2d"

[compat]
BayesNets = "~3.5.2"
CSV = "~0.10.15"
CairoMakie = "~0.15.8"
ColorSchemes = "~3.31.0"
DataFrames = "~1.8.1"
Distributions = "~0.25.123"
KernelDensity = "~0.6.11"
OrderedCollections = "~1.8.1"
PlutoUI = "~0.7.70"
ProgressLogging = "~0.1.6"
TikzGraphs = "~1.4.0"
TikzPictures = "~3.5.1"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.12.6"
manifest_format = "2.0"
project_hash = "ca4fb793dec9ea6eecf863e08e65beb3b860bd4c"

[[deps.AbstractFFTs]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "d92ad398961a3ed262d8bf04a1a2b8340f915fef"
uuid = "621f4979-c628-5d54-868e-fcf4e3e8185c"
version = "1.5.0"
weakdeps = ["ChainRulesCore", "Test"]

    [deps.AbstractFFTs.extensions]
    AbstractFFTsChainRulesCoreExt = "ChainRulesCore"
    AbstractFFTsTestExt = "Test"

[[deps.AbstractPlutoDingetjes]]
deps = ["Pkg"]
git-tree-sha1 = "6e1d2a35f2f90a4bc7c2ed98079b2ba09c35b83a"
uuid = "6e696c72-6542-2067-7265-42206c756150"
version = "1.3.2"

[[deps.AbstractTrees]]
git-tree-sha1 = "2d9c9a55f9c93e8887ad391fbae72f8ef55e1177"
uuid = "1520ce14-60c1-5f80-bbc7-55ef81b5835c"
version = "0.4.5"

[[deps.Adapt]]
deps = ["LinearAlgebra", "Requires"]
git-tree-sha1 = "7e35fca2bdfba44d797c53dfe63a51fabf39bfc0"
uuid = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
version = "4.4.0"
weakdeps = ["SparseArrays", "StaticArrays"]

    [deps.Adapt.extensions]
    AdaptSparseArraysExt = "SparseArrays"
    AdaptStaticArraysExt = "StaticArrays"

[[deps.AdaptivePredicates]]
git-tree-sha1 = "7e651ea8d262d2d74ce75fdf47c4d63c07dba7a6"
uuid = "35492f91-a3bd-45ad-95db-fcad7dcfedb7"
version = "1.2.0"

[[deps.AliasTables]]
deps = ["PtrArrays", "Random"]
git-tree-sha1 = "9876e1e164b144ca45e9e3198d0b689cadfed9ff"
uuid = "66dad0bd-aa9a-41b7-9441-69ab47430ed8"
version = "1.1.3"

[[deps.Animations]]
deps = ["Colors"]
git-tree-sha1 = "e092fa223bf66a3c41f9c022bd074d916dc303e7"
uuid = "27a7e980-b3e6-11e9-2bcd-0b925532e340"
version = "0.4.2"

[[deps.ArgCheck]]
git-tree-sha1 = "f9e9a66c9b7be1ad7372bbd9b062d9230c30c5ce"
uuid = "dce04be8-c92d-5529-be00-80e4d2c0e197"
version = "2.5.0"

[[deps.ArgTools]]
uuid = "0dad84c5-d112-42e6-8d28-ef12dabb789f"
version = "1.1.2"

[[deps.ArnoldiMethod]]
deps = ["LinearAlgebra", "Random", "StaticArrays"]
git-tree-sha1 = "d57bd3762d308bded22c3b82d033bff85f6195c6"
uuid = "ec485272-7323-5ecc-a04f-4719b315124d"
version = "0.4.0"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.Automa]]
deps = ["PrecompileTools", "SIMD", "TranscodingStreams"]
git-tree-sha1 = "a8f503e8e1a5f583fbef15a8440c8c7e32185df2"
uuid = "67c07d97-cdcb-5c2c-af73-a7f9c32a568b"
version = "1.1.0"

[[deps.AxisAlgorithms]]
deps = ["LinearAlgebra", "Random", "SparseArrays", "WoodburyMatrices"]
git-tree-sha1 = "01b8ccb13d68535d73d2b0c23e39bd23155fb712"
uuid = "13072b0f-2c55-5437-9ae7-d433b7a33950"
version = "1.1.0"

[[deps.AxisArrays]]
deps = ["Dates", "IntervalSets", "IterTools", "RangeArrays"]
git-tree-sha1 = "4126b08903b777c88edf1754288144a0492c05ad"
uuid = "39de3d68-74b9-583c-8d2d-e117c070f3a9"
version = "0.4.8"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"
version = "1.11.0"

[[deps.BaseDirs]]
git-tree-sha1 = "bca794632b8a9bbe159d56bf9e31c422671b35e0"
uuid = "18cc8868-cbac-4acf-b575-c8ff214dc66f"
version = "1.3.2"

[[deps.BayesNets]]
deps = ["CliqueTrees", "DataFrames", "DataStructures", "Dates", "Discretizers", "Distributions", "GraphPlot", "Graphs", "IterTools", "LightXML", "LinearAlgebra", "Parameters", "Printf", "Random", "Reexport", "Requires", "SparseArrays", "SpecialFunctions", "Statistics", "StatsBase"]
git-tree-sha1 = "bb8daf1976a75c29369f55a46938185267a6c104"
uuid = "ba4760a4-c768-5bed-964b-cf806dc591cb"
version = "3.5.2"

[[deps.Bzip2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1b96ea4a01afe0ea4090c5c8039690672dd13f2e"
uuid = "6e34b625-4abd-537c-b88f-471c36dfa7a0"
version = "1.0.9+0"

[[deps.CEnum]]
git-tree-sha1 = "389ad5c84de1ae7cf0e28e381131c98ea87d54fc"
uuid = "fa961155-64e5-5f13-b03f-caf6b980ea82"
version = "0.5.0"

[[deps.CRC32c]]
uuid = "8bf52ea8-c179-5cab-976a-9e18b702a9bc"
version = "1.11.0"

[[deps.CRlibm]]
deps = ["CRlibm_jll"]
git-tree-sha1 = "66188d9d103b92b6cd705214242e27f5737a1e5e"
uuid = "96374032-68de-5a5b-8d9e-752f78720389"
version = "1.0.2"

[[deps.CRlibm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "e329286945d0cfc04456972ea732551869af1cfc"
uuid = "4e9b3aee-d8a1-5a3d-ad8b-7d824db253f0"
version = "1.0.1+0"

[[deps.CSV]]
deps = ["CodecZlib", "Dates", "FilePathsBase", "InlineStrings", "Mmap", "Parsers", "PooledArrays", "PrecompileTools", "SentinelArrays", "Tables", "Unicode", "WeakRefStrings", "WorkerUtilities"]
git-tree-sha1 = "deddd8725e5e1cc49ee205a1964256043720a6c3"
uuid = "336ed68f-0bac-5ca0-87d4-7b16caf5d00b"
version = "0.10.15"

[[deps.Cairo]]
deps = ["Cairo_jll", "Colors", "Glib_jll", "Graphics", "Libdl", "Pango_jll"]
git-tree-sha1 = "71aa551c5c33f1a4415867fe06b7844faadb0ae9"
uuid = "159f3aea-2a34-519c-b102-8c37f9878175"
version = "1.1.1"

[[deps.CairoMakie]]
deps = ["CRC32c", "Cairo", "Cairo_jll", "Colors", "FileIO", "FreeType", "GeometryBasics", "LinearAlgebra", "Makie", "PrecompileTools"]
git-tree-sha1 = "5017d6849aff775febd36049f7d926a5fb6677ec"
uuid = "13f3f980-e62b-5c42-98c6-ff1f3baf88f0"
version = "0.15.8"

[[deps.Cairo_jll]]
deps = ["Artifacts", "Bzip2_jll", "CompilerSupportLibraries_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "JLLWrappers", "LZO_jll", "Libdl", "Pixman_jll", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "2ac646d71d0d24b44f3f8c84da8c9f4d70fb67df"
uuid = "83423d85-b0ee-5818-9007-b63ccbeb887a"
version = "1.18.4+0"

[[deps.ChainRulesCore]]
deps = ["Compat", "LinearAlgebra"]
git-tree-sha1 = "e4c6a16e77171a5f5e25e9646617ab1c276c5607"
uuid = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
version = "1.26.0"
weakdeps = ["SparseArrays"]

    [deps.ChainRulesCore.extensions]
    ChainRulesCoreSparseArraysExt = "SparseArrays"

[[deps.CliqueTrees]]
deps = ["AbstractTrees", "ArgCheck", "DataStructures", "Graphs", "LinearAlgebra", "SparseArrays"]
git-tree-sha1 = "0b99fafdd9795e3d2ade99eaa8890b7db6717fea"
uuid = "60701a23-6482-424a-84db-faee86b9b1f8"
version = "0.5.2"

    [deps.CliqueTrees.extensions]
    AMDExt = "AMD"
    CatlabExt = "Catlab"
    LaplaciansExt = "Laplacians"
    MetisExt = "Metis"
    TreeWidthSolverExt = "TreeWidthSolver"

    [deps.CliqueTrees.weakdeps]
    AMD = "14f7f29c-3bd6-536c-9a0b-7339e30b5a3e"
    Catlab = "134e5e36-593f-5add-ad60-77f754baafbe"
    Laplacians = "6f8e5838-0efe-5de0-80a3-5fb4f8dbb1de"
    Metis = "2679e427-3c69-5b7f-982b-ece356f1e94b"
    TreeWidthSolver = "7d267fc5-9ace-409f-a54c-cd2374872a55"

[[deps.CodecZlib]]
deps = ["TranscodingStreams", "Zlib_jll"]
git-tree-sha1 = "962834c22b66e32aa10f7611c08c8ca4e20749a9"
uuid = "944b1d66-785c-5afd-91f1-9de20f533193"
version = "0.7.8"

[[deps.ColorBrewer]]
deps = ["Colors", "JSON"]
git-tree-sha1 = "07da79661b919001e6863b81fc572497daa58349"
uuid = "a2cac450-b92f-5266-8821-25eda20663c8"
version = "0.4.2"

[[deps.ColorSchemes]]
deps = ["ColorTypes", "ColorVectorSpace", "Colors", "FixedPointNumbers", "PrecompileTools", "Random"]
git-tree-sha1 = "b0fd3f56fa442f81e0a47815c92245acfaaa4e34"
uuid = "35d6a980-a343-548e-a6ea-1d62b119f2f4"
version = "3.31.0"

[[deps.ColorTypes]]
deps = ["FixedPointNumbers", "Random"]
git-tree-sha1 = "67e11ee83a43eb71ddc950302c53bf33f0690dfe"
uuid = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
version = "0.12.1"
weakdeps = ["StyledStrings"]

    [deps.ColorTypes.extensions]
    StyledStringsExt = "StyledStrings"

[[deps.ColorVectorSpace]]
deps = ["ColorTypes", "FixedPointNumbers", "LinearAlgebra", "Requires", "Statistics", "TensorCore"]
git-tree-sha1 = "8b3b6f87ce8f65a2b4f857528fd8d70086cd72b1"
uuid = "c3611d14-8923-5661-9e6a-0046d554d3a4"
version = "0.11.0"
weakdeps = ["SpecialFunctions"]

    [deps.ColorVectorSpace.extensions]
    SpecialFunctionsExt = "SpecialFunctions"

[[deps.Colors]]
deps = ["ColorTypes", "FixedPointNumbers", "Reexport"]
git-tree-sha1 = "37ea44092930b1811e666c3bc38065d7d87fcc74"
uuid = "5ae59095-9a9b-59fe-a467-6f913c188581"
version = "0.13.1"

[[deps.Compat]]
deps = ["TOML", "UUIDs"]
git-tree-sha1 = "9d8a54ce4b17aa5bdce0ea5c34bc5e7c340d16ad"
uuid = "34da2185-b29b-5c13-b0c7-acf172513d20"
version = "4.18.1"
weakdeps = ["Dates", "LinearAlgebra"]

    [deps.Compat.extensions]
    CompatLinearAlgebraExt = "LinearAlgebra"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.3.0+1"

[[deps.Compose]]
deps = ["Base64", "Colors", "DataStructures", "Dates", "IterTools", "JSON", "LinearAlgebra", "Measures", "Printf", "Random", "Requires", "Statistics", "UUIDs"]
git-tree-sha1 = "b137aa32bfe5b89996f8f87825b64ac41b9f2e16"
uuid = "a81c6b42-2e10-5240-aca2-a61377ecd94b"
version = "0.9.6"

[[deps.ComputePipeline]]
deps = ["Observables", "Preferences"]
git-tree-sha1 = "76dab592fa553e378f9dd8adea16fe2591aa3daa"
uuid = "95dc2771-c249-4cd0-9c9f-1f3b4330693c"
version = "0.1.6"

[[deps.ConstructionBase]]
git-tree-sha1 = "b4b092499347b18a015186eae3042f72267106cb"
uuid = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
version = "1.6.0"
weakdeps = ["IntervalSets", "LinearAlgebra", "StaticArrays"]

    [deps.ConstructionBase.extensions]
    ConstructionBaseIntervalSetsExt = "IntervalSets"
    ConstructionBaseLinearAlgebraExt = "LinearAlgebra"
    ConstructionBaseStaticArraysExt = "StaticArrays"

[[deps.Contour]]
git-tree-sha1 = "439e35b0b36e2e5881738abc8857bd92ad6ff9a8"
uuid = "d38c429a-6771-53c6-b99e-75d170b6e991"
version = "0.6.3"

[[deps.Crayons]]
git-tree-sha1 = "249fe38abf76d48563e2f4556bebd215aa317e15"
uuid = "a8cc5b0e-0ffa-5ad4-8c14-923d3ee1735f"
version = "4.1.1"

[[deps.DataAPI]]
git-tree-sha1 = "abe83f3a2f1b857aac70ef8b269080af17764bbe"
uuid = "9a962f9c-6df0-11e9-0e5d-c546b8b5ee8a"
version = "1.16.0"

[[deps.DataFrames]]
deps = ["Compat", "DataAPI", "DataStructures", "Future", "InlineStrings", "InvertedIndices", "IteratorInterfaceExtensions", "LinearAlgebra", "Markdown", "Missings", "PooledArrays", "PrecompileTools", "PrettyTables", "Printf", "Random", "Reexport", "SentinelArrays", "SortingAlgorithms", "Statistics", "TableTraits", "Tables", "Unicode"]
git-tree-sha1 = "d8928e9169ff76c6281f39a659f9bca3a573f24c"
uuid = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
version = "1.8.1"

[[deps.DataStructures]]
deps = ["Compat", "InteractiveUtils", "OrderedCollections"]
git-tree-sha1 = "4e1fe97fdaed23e9dc21d4d664bea76b65fc50a0"
uuid = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
version = "0.18.22"

[[deps.DataValueInterfaces]]
git-tree-sha1 = "bfc1187b79289637fa0ef6d4436ebdfe6905cbd6"
uuid = "e2d170a0-9d28-54be-80f0-106bbe20a464"
version = "1.0.0"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"
version = "1.11.0"

[[deps.DelaunayTriangulation]]
deps = ["AdaptivePredicates", "EnumX", "ExactPredicates", "Random"]
git-tree-sha1 = "c55f5a9fd67bdbc8e089b5a3111fe4292986a8e8"
uuid = "927a84f5-c5f4-47a5-9785-b46e178433df"
version = "1.6.6"

[[deps.DelimitedFiles]]
deps = ["Mmap"]
git-tree-sha1 = "9e2f36d3c96a820c678f2f1f1782582fcf685bae"
uuid = "8bb1440f-4735-579b-a4ab-409b98df4dab"
version = "1.9.1"

[[deps.Discretizers]]
deps = ["DataStructures", "SpecialFunctions", "Statistics", "StatsBase"]
git-tree-sha1 = "3ac8e0ed0f999053c897bc5d2adf1c01d16afc00"
uuid = "6e83dbb3-75ca-525b-8ae2-3751f0dd50b4"
version = "3.2.4"

[[deps.Distributed]]
deps = ["Random", "Serialization", "Sockets"]
uuid = "8ba89e20-285c-5b6f-9357-94700520ee1b"
version = "1.11.0"

[[deps.Distributions]]
deps = ["AliasTables", "FillArrays", "LinearAlgebra", "PDMats", "Printf", "QuadGK", "Random", "SpecialFunctions", "Statistics", "StatsAPI", "StatsBase", "StatsFuns"]
git-tree-sha1 = "fbcc7610f6d8348428f722ecbe0e6cfe22e672c6"
uuid = "31c24e10-a181-5473-b8eb-7969acd0382f"
version = "0.25.123"

    [deps.Distributions.extensions]
    DistributionsChainRulesCoreExt = "ChainRulesCore"
    DistributionsDensityInterfaceExt = "DensityInterface"
    DistributionsTestExt = "Test"

    [deps.Distributions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    DensityInterface = "b429d917-457f-4dbc-8f4c-0cc954292b1d"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[[deps.DocStringExtensions]]
git-tree-sha1 = "7442a5dfe1ebb773c29cc2962a8980f47221d76c"
uuid = "ffbed154-4ef7-542d-bbb7-c09d3a79fcae"
version = "0.9.5"

[[deps.Downloads]]
deps = ["ArgTools", "FileWatching", "LibCURL", "NetworkOptions"]
uuid = "f43a241f-c20a-4ad4-852c-f6b1247861c6"
version = "1.7.0"

[[deps.EarCut_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "e3290f2d49e661fbd94046d7e3726ffcb2d41053"
uuid = "5ae413db-bbd1-5e63-b57d-d24a61df00f5"
version = "2.2.4+0"

[[deps.EnumX]]
git-tree-sha1 = "7bebc8aad6ee6217c78c5ddcf7ed289d65d0263e"
uuid = "4e289a0a-7415-4d19-859d-a7e5c4648b56"
version = "1.0.6"

[[deps.ExactPredicates]]
deps = ["IntervalArithmetic", "Random", "StaticArrays"]
git-tree-sha1 = "83231673ea4d3d6008ac74dc5079e77ab2209d8f"
uuid = "429591f6-91af-11e9-00e2-59fbe8cec110"
version = "2.2.9"

[[deps.Expat_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "27af30de8b5445644e8ffe3bcb0d72049c089cf1"
uuid = "2e619515-83b5-522b-bb60-26c02a35a201"
version = "2.7.3+0"

[[deps.Extents]]
git-tree-sha1 = "b309b36a9e02fe7be71270dd8c0fd873625332b4"
uuid = "411431e0-e8b7-467b-b5e0-f676ba4f2910"
version = "0.1.6"

[[deps.FFMPEG_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "JLLWrappers", "LAME_jll", "Libdl", "Ogg_jll", "OpenSSL_jll", "Opus_jll", "PCRE2_jll", "Zlib_jll", "libaom_jll", "libass_jll", "libfdk_aac_jll", "libvorbis_jll", "x264_jll", "x265_jll"]
git-tree-sha1 = "8cc47f299902e13f90405ddb5bf87e5d474c0d38"
uuid = "b22a6f82-2f65-5046-a5b2-351ab43fb4e5"
version = "6.1.2+0"

[[deps.FFTA]]
deps = ["AbstractFFTs", "DocStringExtensions", "LinearAlgebra", "MuladdMacro", "Primes", "Random", "Reexport"]
git-tree-sha1 = "65e55303b72f4a567a51b174dd2c47496efeb95a"
uuid = "b86e33f2-c0db-4aa1-a6e0-ab43e668529e"
version = "0.3.1"

[[deps.FileIO]]
deps = ["Pkg", "Requires", "UUIDs"]
git-tree-sha1 = "6522cfb3b8fe97bec632252263057996cbd3de20"
uuid = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
version = "1.18.0"

    [deps.FileIO.extensions]
    HTTPExt = "HTTP"

    [deps.FileIO.weakdeps]
    HTTP = "cd3eb016-35fb-5094-929b-558a96fad6f3"

[[deps.FilePaths]]
deps = ["FilePathsBase", "MacroTools", "Reexport"]
git-tree-sha1 = "a1b2fbfe98503f15b665ed45b3d149e5d8895e4c"
uuid = "8fc22ac5-c921-52a6-82fd-178b2807b824"
version = "0.9.0"

    [deps.FilePaths.extensions]
    FilePathsGlobExt = "Glob"
    FilePathsURIParserExt = "URIParser"
    FilePathsURIsExt = "URIs"

    [deps.FilePaths.weakdeps]
    Glob = "c27321d9-0574-5035-807b-f59d2c89b15c"
    URIParser = "30578b45-9adc-5946-b283-645ec420af67"
    URIs = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"

[[deps.FilePathsBase]]
deps = ["Compat", "Dates"]
git-tree-sha1 = "3bab2c5aa25e7840a4b065805c0cdfc01f3068d2"
uuid = "48062228-2e41-5def-b9a4-89aafe57970f"
version = "0.9.24"
weakdeps = ["Mmap", "Test"]

    [deps.FilePathsBase.extensions]
    FilePathsBaseMmapExt = "Mmap"
    FilePathsBaseTestExt = "Test"

[[deps.FileWatching]]
uuid = "7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"
version = "1.11.0"

[[deps.FillArrays]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "2f979084d1e13948a3352cf64a25df6bd3b4dca3"
uuid = "1a297f60-69ca-5386-bcde-b61e274b549b"
version = "1.16.0"
weakdeps = ["PDMats", "SparseArrays", "StaticArrays", "Statistics"]

    [deps.FillArrays.extensions]
    FillArraysPDMatsExt = "PDMats"
    FillArraysSparseArraysExt = "SparseArrays"
    FillArraysStaticArraysExt = "StaticArrays"
    FillArraysStatisticsExt = "Statistics"

[[deps.FixedPointNumbers]]
deps = ["Statistics"]
git-tree-sha1 = "05882d6995ae5c12bb5f36dd2ed3f61c98cbb172"
uuid = "53c48c17-4a7d-5ca2-90c5-79b7896eea93"
version = "0.8.5"

[[deps.Fontconfig_jll]]
deps = ["Artifacts", "Bzip2_jll", "Expat_jll", "FreeType2_jll", "JLLWrappers", "Libdl", "Libuuid_jll", "Zlib_jll"]
git-tree-sha1 = "f85dac9a96a01087df6e3a749840015a0ca3817d"
uuid = "a3f928ae-7b40-5064-980b-68af3947d34b"
version = "2.17.1+0"

[[deps.Format]]
git-tree-sha1 = "9c68794ef81b08086aeb32eeaf33531668d5f5fc"
uuid = "1fa38f19-a742-5d3f-a2b9-30dd87b9d5f8"
version = "1.3.7"

[[deps.FreeType]]
deps = ["CEnum", "FreeType2_jll"]
git-tree-sha1 = "907369da0f8e80728ab49c1c7e09327bf0d6d999"
uuid = "b38be410-82b0-50bf-ab77-7b57e271db43"
version = "4.1.1"

[[deps.FreeType2_jll]]
deps = ["Artifacts", "Bzip2_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "2c5512e11c791d1baed2049c5652441b28fc6a31"
uuid = "d7e528f0-a631-5988-bf34-fe36492bcfd7"
version = "2.13.4+0"

[[deps.FreeTypeAbstraction]]
deps = ["BaseDirs", "ColorVectorSpace", "Colors", "FreeType", "GeometryBasics", "Mmap"]
git-tree-sha1 = "4ebb930ef4a43817991ba35db6317a05e59abd11"
uuid = "663a7486-cb36-511b-a19d-713bb74d65c9"
version = "0.10.8"

[[deps.FriBidi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "7a214fdac5ed5f59a22c2d9a885a16da1c74bbc7"
uuid = "559328eb-81f9-559d-9380-de523a88c83c"
version = "1.0.17+0"

[[deps.Future]]
deps = ["Random"]
uuid = "9fa8497b-333b-5362-9e8d-4d0656e87820"
version = "1.11.0"

[[deps.GeometryBasics]]
deps = ["EarCut_jll", "Extents", "IterTools", "LinearAlgebra", "PrecompileTools", "Random", "StaticArrays"]
git-tree-sha1 = "1f5a80f4ed9f5a4aada88fc2db456e637676414b"
uuid = "5c1252a2-5f33-56bf-86c9-59e7332b4326"
version = "0.5.10"

    [deps.GeometryBasics.extensions]
    GeometryBasicsGeoInterfaceExt = "GeoInterface"

    [deps.GeometryBasics.weakdeps]
    GeoInterface = "cf35fbd7-0cd7-5166-be24-54bfbe79505f"

[[deps.Gettext_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl", "Libiconv_jll", "Pkg", "XML2_jll"]
git-tree-sha1 = "9b02998aba7bf074d14de89f9d37ca24a1a0b046"
uuid = "78b55507-aeef-58d4-861c-77aaff3498b1"
version = "0.21.0+0"

[[deps.Giflib_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "6570366d757b50fabae9f4315ad74d2e40c0560a"
uuid = "59f7168a-df46-5410-90c8-f2779963d0ec"
version = "5.2.3+0"

[[deps.Glib_jll]]
deps = ["Artifacts", "Gettext_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Libiconv_jll", "Libmount_jll", "PCRE2_jll", "Zlib_jll"]
git-tree-sha1 = "b0036b392358c80d2d2124746c2bf3d48d457938"
uuid = "7746bdde-850d-59dc-9ae8-88ece973131d"
version = "2.82.4+0"

[[deps.GraphPlot]]
deps = ["ArnoldiMethod", "Colors", "Compose", "DelimitedFiles", "Graphs", "LinearAlgebra", "Random", "SparseArrays"]
git-tree-sha1 = "066c87e33a8fcc3518c9e9970a1cbf85aa79fd6c"
uuid = "a2cc645c-3eea-5389-862e-a155d0052231"
version = "0.6.2"

[[deps.Graphics]]
deps = ["Colors", "LinearAlgebra", "NaNMath"]
git-tree-sha1 = "a641238db938fff9b2f60d08ed9030387daf428c"
uuid = "a2bd30eb-e257-5431-a919-1863eab51364"
version = "1.1.3"

[[deps.Graphite2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "8a6dbda1fd736d60cc477d99f2e7a042acfa46e8"
uuid = "3b182d85-2403-5c21-9c21-1e1f0cc25472"
version = "1.3.15+0"

[[deps.Graphs]]
deps = ["ArnoldiMethod", "DataStructures", "Distributed", "Inflate", "LinearAlgebra", "Random", "SharedArrays", "SimpleTraits", "SparseArrays", "Statistics"]
git-tree-sha1 = "7a98c6502f4632dbe9fb1973a4244eaa3324e84d"
uuid = "86223c79-3864-5bf0-83f7-82e725a168b6"
version = "1.13.1"

[[deps.GridLayoutBase]]
deps = ["GeometryBasics", "InteractiveUtils", "Observables"]
git-tree-sha1 = "93d5c27c8de51687a2c70ec0716e6e76f298416f"
uuid = "3955a311-db13-416c-9275-1d80ed98e5e9"
version = "0.11.2"

[[deps.Grisu]]
git-tree-sha1 = "53bb909d1151e57e2484c3d1b53e19552b887fb2"
uuid = "42e2da0e-8278-4e71-bc24-59509adca0fe"
version = "1.0.2"

[[deps.HarfBuzz_ICU_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "Graphite2_jll", "HarfBuzz_jll", "ICU_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Pkg"]
git-tree-sha1 = "6ccbc4fdf65c8197738c2d68cc55b74b19c97ac2"
uuid = "655565e8-fb53-5cb3-b0cd-aec1ca0647ea"
version = "2.8.1+0"

[[deps.HarfBuzz_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "Graphite2_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Pkg"]
git-tree-sha1 = "129acf094d168394e80ee1dc4bc06ec835e510a3"
uuid = "2e76f6c2-a576-52d4-95c1-20adfe4de566"
version = "2.8.1+1"

[[deps.HypergeometricFunctions]]
deps = ["LinearAlgebra", "OpenLibm_jll", "SpecialFunctions"]
git-tree-sha1 = "68c173f4f449de5b438ee67ed0c9c748dc31a2ec"
uuid = "34004b35-14d8-5ef3-9330-4cdb6864b03a"
version = "0.3.28"

[[deps.Hyperscript]]
deps = ["Test"]
git-tree-sha1 = "179267cfa5e712760cd43dcae385d7ea90cc25a4"
uuid = "47d2ed2b-36de-50cf-bf87-49c2cf4b8b91"
version = "0.0.5"

[[deps.HypertextLiteral]]
deps = ["Tricks"]
git-tree-sha1 = "7134810b1afce04bbc1045ca1985fbe81ce17653"
uuid = "ac1192a8-f4b3-4bfe-ba22-af5b92cd3ab2"
version = "0.9.5"

[[deps.ICU_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "20b6765a3016e1fca0c9c93c80d50061b94218b7"
uuid = "a51ab1cf-af8e-5615-a023-bc2c838bba6b"
version = "69.1.0+0"

[[deps.IOCapture]]
deps = ["Logging", "Random"]
git-tree-sha1 = "b6d6bfdd7ce25b0f9b2f6b3dd56b2673a66c8770"
uuid = "b5f81e59-6552-4d32-b1f0-c071b021bf89"
version = "0.2.5"

[[deps.ImageAxes]]
deps = ["AxisArrays", "ImageBase", "ImageCore", "Reexport", "SimpleTraits"]
git-tree-sha1 = "e12629406c6c4442539436581041d372d69c55ba"
uuid = "2803e5a7-5153-5ecf-9a86-9b4c37f5f5ac"
version = "0.6.12"

[[deps.ImageBase]]
deps = ["ImageCore", "Reexport"]
git-tree-sha1 = "eb49b82c172811fd2c86759fa0553a2221feb909"
uuid = "c817782e-172a-44cc-b673-b171935fbb9e"
version = "0.1.7"

[[deps.ImageCore]]
deps = ["ColorVectorSpace", "Colors", "FixedPointNumbers", "MappedArrays", "MosaicViews", "OffsetArrays", "PaddedViews", "PrecompileTools", "Reexport"]
git-tree-sha1 = "8c193230235bbcee22c8066b0374f63b5683c2d3"
uuid = "a09fc81d-aa75-5fe9-8630-4744c3626534"
version = "0.10.5"

[[deps.ImageIO]]
deps = ["FileIO", "IndirectArrays", "JpegTurbo", "LazyModules", "Netpbm", "OpenEXR", "PNGFiles", "QOI", "Sixel", "TiffImages", "UUIDs", "WebP"]
git-tree-sha1 = "696144904b76e1ca433b886b4e7edd067d76cbf7"
uuid = "82e4d734-157c-48bb-816b-45c225c6df19"
version = "0.6.9"

[[deps.ImageMetadata]]
deps = ["AxisArrays", "ImageAxes", "ImageBase", "ImageCore"]
git-tree-sha1 = "2a81c3897be6fbcde0802a0ebe6796d0562f63ec"
uuid = "bc367c6b-8a6b-528e-b4bd-a4b897500b49"
version = "0.9.10"

[[deps.Imath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "dcc8d0cd653e55213df9b75ebc6fe4a8d3254c65"
uuid = "905a6f67-0a94-5f89-b386-d35d92009cd1"
version = "3.2.2+0"

[[deps.IndirectArrays]]
git-tree-sha1 = "012e604e1c7458645cb8b436f8fba789a51b257f"
uuid = "9b13fd28-a010-5f03-acff-a1bbcff69959"
version = "1.0.0"

[[deps.Inflate]]
git-tree-sha1 = "d1b1b796e47d94588b3757fe84fbf65a5ec4a80d"
uuid = "d25df0c9-e2be-5dd7-82c8-3ad0b3e990b9"
version = "0.1.5"

[[deps.InlineStrings]]
git-tree-sha1 = "8f3d257792a522b4601c24a577954b0a8cd7334d"
uuid = "842dd82b-1e85-43dc-bf29-5d0ee9dffc48"
version = "1.4.5"

    [deps.InlineStrings.extensions]
    ArrowTypesExt = "ArrowTypes"
    ParsersExt = "Parsers"

    [deps.InlineStrings.weakdeps]
    ArrowTypes = "31f734f8-188a-4ce0-8406-c8a06bd891cd"
    Parsers = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"

[[deps.IntegerMathUtils]]
git-tree-sha1 = "4c1acff2dc6b6967e7e750633c50bc3b8d83e617"
uuid = "18e54dd8-cb9d-406c-a71d-865a43cbb235"
version = "0.1.3"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"
version = "1.11.0"

[[deps.Interpolations]]
deps = ["Adapt", "AxisAlgorithms", "ChainRulesCore", "LinearAlgebra", "OffsetArrays", "Random", "Ratios", "SharedArrays", "SparseArrays", "StaticArrays", "WoodburyMatrices"]
git-tree-sha1 = "65d505fa4c0d7072990d659ef3fc086eb6da8208"
uuid = "a98d9a8b-a2ab-59e6-89dd-64a1c18fca59"
version = "0.16.2"

    [deps.Interpolations.extensions]
    InterpolationsForwardDiffExt = "ForwardDiff"
    InterpolationsUnitfulExt = "Unitful"

    [deps.Interpolations.weakdeps]
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.IntervalArithmetic]]
deps = ["CRlibm", "MacroTools", "OpenBLASConsistentFPCSR_jll", "Printf", "Random", "RoundingEmulator"]
git-tree-sha1 = "02b61501dbe6da3b927cc25dacd7ce32390ee970"
uuid = "d1acc4aa-44c8-5952-acd4-ba5d80a2a253"
version = "1.0.2"

    [deps.IntervalArithmetic.extensions]
    IntervalArithmeticArblibExt = "Arblib"
    IntervalArithmeticDiffRulesExt = "DiffRules"
    IntervalArithmeticForwardDiffExt = "ForwardDiff"
    IntervalArithmeticIntervalSetsExt = "IntervalSets"
    IntervalArithmeticLinearAlgebraExt = "LinearAlgebra"
    IntervalArithmeticRecipesBaseExt = "RecipesBase"
    IntervalArithmeticSparseArraysExt = "SparseArrays"

    [deps.IntervalArithmetic.weakdeps]
    Arblib = "fb37089c-8514-4489-9461-98f9c8763369"
    DiffRules = "b552c78f-8df3-52c6-915a-8e097449b14b"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    RecipesBase = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"

[[deps.IntervalSets]]
git-tree-sha1 = "d966f85b3b7a8e49d034d27a189e9a4874b4391a"
uuid = "8197267c-284f-5f27-9208-e0e47529a953"
version = "0.7.13"

    [deps.IntervalSets.extensions]
    IntervalSetsRandomExt = "Random"
    IntervalSetsRecipesBaseExt = "RecipesBase"
    IntervalSetsStatisticsExt = "Statistics"

    [deps.IntervalSets.weakdeps]
    Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
    RecipesBase = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
    Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[[deps.InverseFunctions]]
git-tree-sha1 = "a779299d77cd080bf77b97535acecd73e1c5e5cb"
uuid = "3587e190-3f89-42d0-90ee-14403ec27112"
version = "0.1.17"
weakdeps = ["Dates", "Test"]

    [deps.InverseFunctions.extensions]
    InverseFunctionsDatesExt = "Dates"
    InverseFunctionsTestExt = "Test"

[[deps.InvertedIndices]]
git-tree-sha1 = "6da3c4316095de0f5ee2ebd875df8721e7e0bdbe"
uuid = "41ab1584-1d38-5bbf-9106-f11c6c58b48f"
version = "1.3.1"

[[deps.IrrationalConstants]]
git-tree-sha1 = "b2d91fe939cae05960e760110b328288867b5758"
uuid = "92d709cd-6900-40b7-9082-c6be49f344b6"
version = "0.2.6"

[[deps.Isoband]]
deps = ["isoband_jll"]
git-tree-sha1 = "f9b6d97355599074dc867318950adaa6f9946137"
uuid = "f1662d9f-8043-43de-a69a-05efc1cc6ff4"
version = "0.1.1"

[[deps.IterTools]]
git-tree-sha1 = "42d5f897009e7ff2cf88db414a389e5ed1bdd023"
uuid = "c8e1da08-722c-5040-9ed9-7db0dc04731e"
version = "1.10.0"

[[deps.IteratorInterfaceExtensions]]
git-tree-sha1 = "a3f24677c21f5bbe9d2a714f95dcd58337fb2856"
uuid = "82899510-4779-5014-852e-03e436cf321d"
version = "1.0.0"

[[deps.JLLWrappers]]
deps = ["Artifacts", "Preferences"]
git-tree-sha1 = "0533e564aae234aff59ab625543145446d8b6ec2"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.7.1"

[[deps.JSON]]
deps = ["Dates", "Mmap", "Parsers", "Unicode"]
git-tree-sha1 = "31e996f0a15c7b280ba9f76636b3ff9e2ae58c9a"
uuid = "682c06a0-de6a-54ab-a142-c8b1cf79cde6"
version = "0.21.4"

[[deps.JpegTurbo]]
deps = ["CEnum", "FileIO", "ImageCore", "JpegTurbo_jll", "TOML"]
git-tree-sha1 = "9496de8fb52c224a2e3f9ff403947674517317d9"
uuid = "b835a17e-a41a-41e7-81f0-2f016b05efe0"
version = "0.1.6"

[[deps.JpegTurbo_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b6893345fd6658c8e475d40155789f4860ac3b21"
uuid = "aacddb02-875f-59d6-b918-886e6ef4fbf8"
version = "3.1.4+0"

[[deps.JuliaSyntaxHighlighting]]
deps = ["StyledStrings"]
uuid = "ac6e5ff7-fb65-4e79-a425-ec3bc9c03011"
version = "1.12.0"

[[deps.KernelDensity]]
deps = ["Distributions", "DocStringExtensions", "FFTA", "Interpolations", "StatsBase"]
git-tree-sha1 = "4260cfc991b8885bf747801fb60dd4503250e478"
uuid = "5ab0869b-81aa-558d-bb23-cbf5423bbe9b"
version = "0.6.11"

[[deps.LAME_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "059aabebaa7c82ccb853dd4a0ee9d17796f7e1bc"
uuid = "c1c5ebd0-6772-5130-a774-d5fcae4a789d"
version = "3.100.3+0"

[[deps.LERC_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "aaafe88dccbd957a8d82f7d05be9b69172e0cee3"
uuid = "88015f11-f218-50d7-93a8-a6af411a945d"
version = "4.0.1+0"

[[deps.LLVMOpenMP_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "eb62a3deb62fc6d8822c0c4bef73e4412419c5d8"
uuid = "1d63c593-3942-5779-bab2-d838dc0a180e"
version = "18.1.8+0"

[[deps.LZO_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1c602b1127f4751facb671441ca72715cc95938a"
uuid = "dd4b983a-f0e5-5f8d-a1b7-129d4a5fb1ac"
version = "2.10.3+0"

[[deps.LaTeXStrings]]
git-tree-sha1 = "dda21b8cbd6a6c40d9d02a73230f9d70fed6918c"
uuid = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
version = "1.4.0"

[[deps.LazyModules]]
git-tree-sha1 = "a560dd966b386ac9ae60bdd3a3d3a326062d3c3e"
uuid = "8cdb02fc-e678-4876-92c5-9defec4f444e"
version = "0.3.1"

[[deps.LibCURL]]
deps = ["LibCURL_jll", "MozillaCACerts_jll"]
uuid = "b27032c2-a3e7-50c8-80cd-2d36dbcbfd21"
version = "0.6.4"

[[deps.LibCURL_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "OpenSSL_jll", "Zlib_jll", "nghttp2_jll"]
uuid = "deac9b47-8bc7-5906-a0fe-35ac56dc84c0"
version = "8.15.0+0"

[[deps.LibGit2]]
deps = ["LibGit2_jll", "NetworkOptions", "Printf", "SHA"]
uuid = "76f85450-5226-5b5a-8eaa-529ad045b433"
version = "1.11.0"

[[deps.LibGit2_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "OpenSSL_jll"]
uuid = "e37daf67-58a4-590a-8e99-b0245dd2ffc5"
version = "1.9.0+0"

[[deps.LibSSH2_jll]]
deps = ["Artifacts", "Libdl", "OpenSSL_jll"]
uuid = "29816b5a-b9ab-546f-933c-edad1886dfa8"
version = "1.11.3+1"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"
version = "1.11.0"

[[deps.Libffi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "27ecae93dd25ee0909666e6835051dd684cc035e"
uuid = "e9f186c6-92d2-5b65-8a66-fee21dc1b490"
version = "3.2.2+2"

[[deps.Libglvnd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll", "Xorg_libXext_jll"]
git-tree-sha1 = "d36c21b9e7c172a44a10484125024495e2625ac0"
uuid = "7e76a0d4-f3c7-5321-8279-8d96eeed0f29"
version = "1.7.1+1"

[[deps.Libiconv_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "be484f5c92fad0bd8acfef35fe017900b0b73809"
uuid = "94ce4f54-9a6c-5748-9c1c-f9c7231a4531"
version = "1.18.0+0"

[[deps.Libmount_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "3acf07f130a76f87c041cfb2ff7d7284ca67b072"
uuid = "4b2f31a3-9ecc-558c-b454-b3730dcb73e9"
version = "2.41.2+0"

[[deps.Libtiff_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "LERC_jll", "Libdl", "XZ_jll", "Zlib_jll", "Zstd_jll"]
git-tree-sha1 = "f04133fe05eff1667d2054c53d59f9122383fe05"
uuid = "89763e89-9b03-5906-acba-b20f662cd828"
version = "4.7.2+0"

[[deps.Libuuid_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "2a7a12fc0a4e7fb773450d17975322aa77142106"
uuid = "38a345b3-de98-5d2b-a5d3-14cd9215e700"
version = "2.41.2+0"

[[deps.LightXML]]
deps = ["Libdl", "XML2_jll"]
git-tree-sha1 = "aa971a09f0f1fe92fe772713a564aa48abe510df"
uuid = "9c8b4983-aa76-5018-a973-4c85ecc9e179"
version = "0.9.3"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
version = "1.12.0"

[[deps.LittleCMS_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Libtiff_jll"]
git-tree-sha1 = "8e6a74641caf3b84800f2ccd55dc7ab83893c10b"
uuid = "d3a379c0-f9a3-5b72-a4c0-6bf4d2e8af0f"
version = "2.17.0+0"

[[deps.LogExpFunctions]]
deps = ["DocStringExtensions", "IrrationalConstants", "LinearAlgebra"]
git-tree-sha1 = "13ca9e2586b89836fd20cccf56e57e2b9ae7f38f"
uuid = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
version = "0.3.29"

    [deps.LogExpFunctions.extensions]
    LogExpFunctionsChainRulesCoreExt = "ChainRulesCore"
    LogExpFunctionsChangesOfVariablesExt = "ChangesOfVariables"
    LogExpFunctionsInverseFunctionsExt = "InverseFunctions"

    [deps.LogExpFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ChangesOfVariables = "9e997f8a-9a97-42d5-a9f1-ce6bfc15e2c0"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"
version = "1.11.0"

[[deps.MIMEs]]
git-tree-sha1 = "c64d943587f7187e751162b3b84445bbbd79f691"
uuid = "6c6e2e6c-3030-632d-7369-2d6c69616d65"
version = "1.1.0"

[[deps.MacroTools]]
git-tree-sha1 = "1e0228a030642014fe5cfe68c2c0a818f9e3f522"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.16"

[[deps.Makie]]
deps = ["Animations", "Base64", "CRC32c", "ColorBrewer", "ColorSchemes", "ColorTypes", "Colors", "ComputePipeline", "Contour", "Dates", "DelaunayTriangulation", "Distributions", "DocStringExtensions", "Downloads", "FFMPEG_jll", "FileIO", "FilePaths", "FixedPointNumbers", "Format", "FreeType", "FreeTypeAbstraction", "GeometryBasics", "GridLayoutBase", "ImageBase", "ImageIO", "InteractiveUtils", "Interpolations", "IntervalSets", "InverseFunctions", "Isoband", "KernelDensity", "LaTeXStrings", "LinearAlgebra", "MacroTools", "Markdown", "MathTeXEngine", "Observables", "OffsetArrays", "PNGFiles", "Packing", "Pkg", "PlotUtils", "PolygonOps", "PrecompileTools", "Printf", "REPL", "Random", "RelocatableFolders", "Scratch", "ShaderAbstractions", "Showoff", "SignedDistanceFields", "SparseArrays", "Statistics", "StatsBase", "StatsFuns", "StructArrays", "TriplotBase", "UnicodeFun", "Unitful"]
git-tree-sha1 = "d1b974f376c24dad02c873e951c5cd4e351cd7c2"
uuid = "ee78f7c6-11fb-53f2-987a-cfe4a2b5a57a"
version = "0.24.8"

    [deps.Makie.extensions]
    MakieDynamicQuantitiesExt = "DynamicQuantities"

    [deps.Makie.weakdeps]
    DynamicQuantities = "06fc5a27-2a28-4c7c-a15d-362465fb6821"

[[deps.MappedArrays]]
git-tree-sha1 = "0ee4497a4e80dbd29c058fcee6493f5219556f40"
uuid = "dbb5928d-eab1-5f90-85c2-b9b0edb7c900"
version = "0.4.3"

[[deps.Markdown]]
deps = ["Base64", "JuliaSyntaxHighlighting", "StyledStrings"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"
version = "1.11.0"

[[deps.MathTeXEngine]]
deps = ["AbstractTrees", "Automa", "DataStructures", "FreeTypeAbstraction", "GeometryBasics", "LaTeXStrings", "REPL", "RelocatableFolders", "UnicodeFun"]
git-tree-sha1 = "7eb8cdaa6f0e8081616367c10b31b9d9b34bb02a"
uuid = "0a4f8689-d25c-4efe-a92b-7142dfc1aa53"
version = "0.6.7"

[[deps.Measures]]
git-tree-sha1 = "b513cedd20d9c914783d8ad83d08120702bf2c77"
uuid = "442fdcdd-2543-5da2-b0f3-8c86c306513e"
version = "0.3.3"

[[deps.Missings]]
deps = ["DataAPI"]
git-tree-sha1 = "ec4f7fbeab05d7747bdf98eb74d130a2a2ed298d"
uuid = "e1d29d7a-bbdc-5cf2-9ac0-f12de2c33e28"
version = "1.2.0"

[[deps.Mmap]]
uuid = "a63ad114-7e13-5084-954f-fe012c677804"
version = "1.11.0"

[[deps.MosaicViews]]
deps = ["MappedArrays", "OffsetArrays", "PaddedViews", "StackViews"]
git-tree-sha1 = "7b86a5d4d70a9f5cdf2dacb3cbe6d251d1a61dbe"
uuid = "e94cdb99-869f-56ef-bcf0-1ae2bcbe0389"
version = "0.3.4"

[[deps.MozillaCACerts_jll]]
uuid = "14a3606d-f60d-562e-9121-12d972cd8159"
version = "2025.11.4"

[[deps.MuladdMacro]]
git-tree-sha1 = "cac9cc5499c25554cba55cd3c30543cff5ca4fab"
uuid = "46d2c3a1-f734-5fdb-9937-b9b9aeba4221"
version = "0.2.4"

[[deps.NaNMath]]
deps = ["OpenLibm_jll"]
git-tree-sha1 = "9b8215b1ee9e78a293f99797cd31375471b2bcae"
uuid = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
version = "1.1.3"

[[deps.Netpbm]]
deps = ["FileIO", "ImageCore", "ImageMetadata"]
git-tree-sha1 = "d92b107dbb887293622df7697a2223f9f8176fcd"
uuid = "f09324ee-3d7c-5217-9330-fc30815ba969"
version = "1.1.1"

[[deps.NetworkOptions]]
uuid = "ca575930-c2e3-43a9-ace4-1e988b2c1908"
version = "1.3.0"

[[deps.Observables]]
git-tree-sha1 = "7438a59546cf62428fc9d1bc94729146d37a7225"
uuid = "510215fc-4207-5dde-b226-833fc4488ee2"
version = "0.5.5"

[[deps.OffsetArrays]]
git-tree-sha1 = "117432e406b5c023f665fa73dc26e79ec3630151"
uuid = "6fe1bfb0-de20-5000-8ca7-80f57d26f881"
version = "1.17.0"
weakdeps = ["Adapt"]

    [deps.OffsetArrays.extensions]
    OffsetArraysAdaptExt = "Adapt"

[[deps.Ogg_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b6aa4566bb7ae78498a5e68943863fa8b5231b59"
uuid = "e7412a2a-1a6e-54c0-be00-318e2571c051"
version = "1.3.6+0"

[[deps.OpenBLASConsistentFPCSR_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "f2b3b9e52a5eb6a3434c8cca67ad2dde011194f4"
uuid = "6cdc7f73-28fd-5e50-80fb-958a8875b1af"
version = "0.3.30+0"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.29+0"

[[deps.OpenEXR]]
deps = ["Colors", "FileIO", "OpenEXR_jll"]
git-tree-sha1 = "97db9e07fe2091882c765380ef58ec553074e9c7"
uuid = "52e1d378-f018-4a11-a4be-720524705ac7"
version = "0.3.3"

[[deps.OpenEXR_jll]]
deps = ["Artifacts", "Imath_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "df9b7c88c2e7a2e77146223c526bf9e236d5f450"
uuid = "18a262bb-aa17-5467-a713-aee519bc75cb"
version = "3.4.4+0"

[[deps.OpenJpeg_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libtiff_jll", "LittleCMS_jll", "libpng_jll"]
git-tree-sha1 = "215a6666fee6d6b3a6e75f2cc22cb767e2dd393a"
uuid = "643b3616-a352-519d-856d-80112ee9badc"
version = "2.5.5+0"

[[deps.OpenLibm_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "05823500-19ac-5b8b-9628-191a04bc5112"
version = "0.8.7+0"

[[deps.OpenSSL_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "458c3c95-2e84-50aa-8efc-19380b2a3a95"
version = "3.5.4+0"

[[deps.OpenSpecFun_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1346c9208249809840c91b26703912dff463d335"
uuid = "efe28fd5-8261-553b-a9e1-b2916fc3738e"
version = "0.5.6+0"

[[deps.Opus_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e2bb57a313a74b8104064b7efd01406c0a50d2ff"
uuid = "91d4177d-7536-5919-b921-800302f37372"
version = "1.6.1+0"

[[deps.OrderedCollections]]
git-tree-sha1 = "05868e21324cede2207c6f0f466b4bfef6d5e7ee"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "1.8.1"

[[deps.PCRE2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "efcefdf7-47ab-520b-bdef-62a2eaa19f15"
version = "10.44.0+1"

[[deps.PDMats]]
deps = ["LinearAlgebra", "SparseArrays", "SuiteSparse"]
git-tree-sha1 = "f07c06228a1c670ae4c87d1276b92c7c597fdda0"
uuid = "90014a1f-27ba-587c-ab20-58faa44d9150"
version = "0.11.35"

[[deps.PNGFiles]]
deps = ["Base64", "CEnum", "ImageCore", "IndirectArrays", "OffsetArrays", "libpng_jll"]
git-tree-sha1 = "cf181f0b1e6a18dfeb0ee8acc4a9d1672499626c"
uuid = "f57f5aa1-a3ce-4bc8-8ab9-96f992907883"
version = "0.4.4"

[[deps.Packing]]
deps = ["GeometryBasics"]
git-tree-sha1 = "bc5bf2ea3d5351edf285a06b0016788a121ce92c"
uuid = "19eb6ba3-879d-56ad-ad62-d5c202156566"
version = "0.5.1"

[[deps.PaddedViews]]
deps = ["OffsetArrays"]
git-tree-sha1 = "0fac6313486baae819364c52b4f483450a9d793f"
uuid = "5432bcbf-9aad-5242-b902-cca2824c8663"
version = "0.5.12"

[[deps.Pango_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "FriBidi_jll", "Glib_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "9dd97171646850ee607593965ce1f55063d8d3f9"
uuid = "36c8627f-9965-5494-a995-c6b170f724f3"
version = "1.54.0+0"

[[deps.Parameters]]
deps = ["OrderedCollections", "UnPack"]
git-tree-sha1 = "34c0e9ad262e5f7fc75b10a9952ca7692cfc5fbe"
uuid = "d96e819e-fc66-5662-9728-84c9c7592b0a"
version = "0.12.3"

[[deps.Parsers]]
deps = ["Dates", "PrecompileTools", "UUIDs"]
git-tree-sha1 = "7d2f8f21da5db6a806faf7b9b292296da42b2810"
uuid = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"
version = "2.8.3"

[[deps.Pixman_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "LLVMOpenMP_jll", "Libdl"]
git-tree-sha1 = "db76b1ecd5e9715f3d043cec13b2ec93ce015d53"
uuid = "30392449-352a-5448-841d-b1acce4e97dc"
version = "0.44.2+0"

[[deps.Pkg]]
deps = ["Artifacts", "Dates", "Downloads", "FileWatching", "LibGit2", "Libdl", "Logging", "Markdown", "Printf", "Random", "SHA", "TOML", "Tar", "UUIDs", "p7zip_jll"]
uuid = "44cfe95a-1eb2-52ea-b672-e2afdf69b78f"
version = "1.12.1"
weakdeps = ["REPL"]

    [deps.Pkg.extensions]
    REPLExt = "REPL"

[[deps.PkgVersion]]
deps = ["Pkg"]
git-tree-sha1 = "f9501cc0430a26bc3d156ae1b5b0c1b47af4d6da"
uuid = "eebad327-c553-4316-9ea0-9fa01ccd7688"
version = "0.3.3"

[[deps.PlotUtils]]
deps = ["ColorSchemes", "Colors", "Dates", "PrecompileTools", "Printf", "Random", "Reexport", "StableRNGs", "Statistics"]
git-tree-sha1 = "26ca162858917496748aad52bb5d3be4d26a228a"
uuid = "995b91a9-d308-5afd-9ec6-746e21dbc043"
version = "1.4.4"

[[deps.PlutoUI]]
deps = ["AbstractPlutoDingetjes", "Base64", "ColorTypes", "Dates", "Downloads", "FixedPointNumbers", "Hyperscript", "HypertextLiteral", "IOCapture", "InteractiveUtils", "JSON", "Logging", "MIMEs", "Markdown", "Random", "Reexport", "URIs", "UUIDs"]
git-tree-sha1 = "fcfec547342405c7a8529ea896f98c0ffcc4931d"
uuid = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
version = "0.7.70"

[[deps.PolygonOps]]
git-tree-sha1 = "77b3d3605fc1cd0b42d95eba87dfcd2bf67d5ff6"
uuid = "647866c9-e3ac-4575-94e7-e3d426903924"
version = "0.1.2"

[[deps.PooledArrays]]
deps = ["DataAPI", "Future"]
git-tree-sha1 = "36d8b4b899628fb92c2749eb488d884a926614d3"
uuid = "2dfb63ee-cc39-5dd5-95bd-886bf059d720"
version = "1.4.3"

[[deps.Poppler_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "JLLWrappers", "JpegTurbo_jll", "LibCURL_jll", "Libdl", "Libtiff_jll", "OpenJpeg_jll", "libpng_jll"]
git-tree-sha1 = "7dbfb7f61c3aa5def7b7dad3fa344c1c2858a83b"
uuid = "9c32591e-4766-534b-9725-b71a8799265b"
version = "24.6.0+0"

[[deps.PrecompileTools]]
deps = ["Preferences"]
git-tree-sha1 = "07a921781cab75691315adc645096ed5e370cb77"
uuid = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
version = "1.3.3"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "522f093a29b31a93e34eaea17ba055d850edea28"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.5.1"

[[deps.PrettyTables]]
deps = ["Crayons", "LaTeXStrings", "Markdown", "PrecompileTools", "Printf", "REPL", "Reexport", "StringManipulation", "Tables"]
git-tree-sha1 = "c5a07210bd060d6a8491b0ccdee2fa0235fc00bf"
uuid = "08abe8d2-0d0c-5749-adfa-8a2ac140af0d"
version = "3.1.2"

[[deps.Primes]]
deps = ["IntegerMathUtils"]
git-tree-sha1 = "25cdd1d20cd005b52fc12cb6be3f75faaf59bb9b"
uuid = "27ebfcd6-29c5-5fa9-bf4b-fb8fc14df3ae"
version = "0.5.7"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"
version = "1.11.0"

[[deps.ProgressLogging]]
deps = ["Logging", "SHA", "UUIDs"]
git-tree-sha1 = "f0803bc1171e455a04124affa9c21bba5ac4db32"
uuid = "33c8b6b6-d38a-422a-b730-caa89a2f386c"
version = "0.1.6"

[[deps.ProgressMeter]]
deps = ["Distributed", "Printf"]
git-tree-sha1 = "fbb92c6c56b34e1a2c4c36058f68f332bec840e7"
uuid = "92933f4c-e287-5a05-a399-4b506db050ca"
version = "1.11.0"

[[deps.PtrArrays]]
git-tree-sha1 = "1d36ef11a9aaf1e8b74dacc6a731dd1de8fd493d"
uuid = "43287f4e-b6f4-7ad1-bb20-aadabca52c3d"
version = "1.3.0"

[[deps.QOI]]
deps = ["ColorTypes", "FileIO", "FixedPointNumbers"]
git-tree-sha1 = "472daaa816895cb7aee81658d4e7aec901fa1106"
uuid = "4b34888f-f399-49d4-9bb3-47ed5cae4e65"
version = "1.0.2"

[[deps.QuadGK]]
deps = ["DataStructures", "LinearAlgebra"]
git-tree-sha1 = "9da16da70037ba9d701192e27befedefb91ec284"
uuid = "1fd47b50-473d-5c70-9696-f719f8f3bcdc"
version = "2.11.2"

    [deps.QuadGK.extensions]
    QuadGKEnzymeExt = "Enzyme"

    [deps.QuadGK.weakdeps]
    Enzyme = "7da242da-08ed-463a-9acd-ee780be4f1d9"

[[deps.REPL]]
deps = ["InteractiveUtils", "JuliaSyntaxHighlighting", "Markdown", "Sockets", "StyledStrings", "Unicode"]
uuid = "3fa0cd96-eef1-5676-8a61-b3b8758bbffb"
version = "1.11.0"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
version = "1.11.0"

[[deps.RangeArrays]]
git-tree-sha1 = "b9039e93773ddcfc828f12aadf7115b4b4d225f5"
uuid = "b3c3ace0-ae52-54e7-9d0b-2c1406fd6b9d"
version = "0.3.2"

[[deps.Ratios]]
deps = ["Requires"]
git-tree-sha1 = "1342a47bf3260ee108163042310d26f2be5ec90b"
uuid = "c84ed2f1-dad5-54f0-aa8e-dbefe2724439"
version = "0.4.5"
weakdeps = ["FixedPointNumbers"]

    [deps.Ratios.extensions]
    RatiosFixedPointNumbersExt = "FixedPointNumbers"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.RelocatableFolders]]
deps = ["SHA", "Scratch"]
git-tree-sha1 = "ffdaf70d81cf6ff22c2b6e733c900c3321cab864"
uuid = "05181044-ff0b-4ac5-8273-598c1e38db00"
version = "1.0.1"

[[deps.Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "62389eeff14780bfe55195b7204c0d8738436d64"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.3.1"

[[deps.Rmath]]
deps = ["Random", "Rmath_jll"]
git-tree-sha1 = "5b3d50eb374cea306873b371d3f8d3915a018f0b"
uuid = "79098fc4-a85e-5d69-aa6a-4863f24498fa"
version = "0.9.0"

[[deps.Rmath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "58cdd8fb2201a6267e1db87ff148dd6c1dbd8ad8"
uuid = "f50d1b31-88e8-58de-be2c-1cc44531875f"
version = "0.5.1+0"

[[deps.RoundingEmulator]]
git-tree-sha1 = "40b9edad2e5287e05bd413a38f61a8ff55b9557b"
uuid = "5eaf0fd0-dfba-4ccb-bf02-d820a40db705"
version = "0.2.1"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "0.7.0"

[[deps.SIMD]]
deps = ["PrecompileTools"]
git-tree-sha1 = "e24dc23107d426a096d3eae6c165b921e74c18e4"
uuid = "fdea26ae-647d-5447-a871-4b548cad5224"
version = "3.7.2"

[[deps.Scratch]]
deps = ["Dates"]
git-tree-sha1 = "9b81b8393e50b7d4e6d0a9f14e192294d3b7c109"
uuid = "6c6a2e73-6563-6170-7368-637461726353"
version = "1.3.0"

[[deps.SentinelArrays]]
deps = ["Dates", "Random"]
git-tree-sha1 = "ebe7e59b37c400f694f52b58c93d26201387da70"
uuid = "91c51154-3ec4-41a3-a24f-3f23e20d615c"
version = "1.4.9"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"
version = "1.11.0"

[[deps.ShaderAbstractions]]
deps = ["ColorTypes", "FixedPointNumbers", "GeometryBasics", "LinearAlgebra", "Observables", "StaticArrays"]
git-tree-sha1 = "818554664a2e01fc3784becb2eb3a82326a604b6"
uuid = "65257c39-d410-5151-9873-9b3e5be5013e"
version = "0.5.0"

[[deps.SharedArrays]]
deps = ["Distributed", "Mmap", "Random", "Serialization"]
uuid = "1a1011a3-84de-559e-8e89-a11a2f7dc383"
version = "1.11.0"

[[deps.Showoff]]
deps = ["Dates", "Grisu"]
git-tree-sha1 = "91eddf657aca81df9ae6ceb20b959ae5653ad1de"
uuid = "992d4aef-0814-514b-bc4d-f2e9a6c4116f"
version = "1.0.3"

[[deps.SignedDistanceFields]]
deps = ["Statistics"]
git-tree-sha1 = "3949ad92e1c9d2ff0cd4a1317d5ecbba682f4b92"
uuid = "73760f76-fbc4-59ce-8f25-708e95d2df96"
version = "0.4.1"

[[deps.SimpleTraits]]
deps = ["InteractiveUtils", "MacroTools"]
git-tree-sha1 = "be8eeac05ec97d379347584fa9fe2f5f76795bcb"
uuid = "699a6c99-e7fa-54fc-8d76-47d257e15c1d"
version = "0.9.5"

[[deps.Sixel]]
deps = ["Dates", "FileIO", "ImageCore", "IndirectArrays", "OffsetArrays", "REPL", "libsixel_jll"]
git-tree-sha1 = "0494aed9501e7fb65daba895fb7fd57cc38bc743"
uuid = "45858cf5-a6b0-47a3-bbea-62219f50df47"
version = "0.1.5"

[[deps.Sockets]]
uuid = "6462fe0b-24de-5631-8697-dd941f90decc"
version = "1.11.0"

[[deps.SortingAlgorithms]]
deps = ["DataStructures"]
git-tree-sha1 = "64d974c2e6fdf07f8155b5b2ca2ffa9069b608d9"
uuid = "a2af1166-a08f-5f64-846c-94a0d3cef48c"
version = "1.2.2"

[[deps.SparseArrays]]
deps = ["Libdl", "LinearAlgebra", "Random", "Serialization", "SuiteSparse_jll"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
version = "1.12.0"

[[deps.SpecialFunctions]]
deps = ["IrrationalConstants", "LogExpFunctions", "OpenLibm_jll", "OpenSpecFun_jll"]
git-tree-sha1 = "f2685b435df2613e25fc10ad8c26dddb8640f547"
uuid = "276daf66-3868-5448-9aa4-cd146d93841b"
version = "2.6.1"
weakdeps = ["ChainRulesCore"]

    [deps.SpecialFunctions.extensions]
    SpecialFunctionsChainRulesCoreExt = "ChainRulesCore"

[[deps.StableRNGs]]
deps = ["Random"]
git-tree-sha1 = "4f96c596b8c8258cc7d3b19797854d368f243ddc"
uuid = "860ef19b-820b-49d6-a774-d7a799459cd3"
version = "1.0.4"

[[deps.StackViews]]
deps = ["OffsetArrays"]
git-tree-sha1 = "be1cf4eb0ac528d96f5115b4ed80c26a8d8ae621"
uuid = "cae243ae-269e-4f55-b966-ac2d0dc13c15"
version = "0.1.2"

[[deps.StaticArrays]]
deps = ["LinearAlgebra", "PrecompileTools", "Random", "StaticArraysCore"]
git-tree-sha1 = "eee1b9ad8b29ef0d936e3ec9838c7ec089620308"
uuid = "90137ffa-7385-5640-81b9-e52037218182"
version = "1.9.16"
weakdeps = ["ChainRulesCore", "Statistics"]

    [deps.StaticArrays.extensions]
    StaticArraysChainRulesCoreExt = "ChainRulesCore"
    StaticArraysStatisticsExt = "Statistics"

[[deps.StaticArraysCore]]
git-tree-sha1 = "6ab403037779dae8c514bad259f32a447262455a"
uuid = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
version = "1.4.4"

[[deps.Statistics]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "ae3bb1eb3bba077cd276bc5cfc337cc65c3075c0"
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
version = "1.11.1"
weakdeps = ["SparseArrays"]

    [deps.Statistics.extensions]
    SparseArraysExt = ["SparseArrays"]

[[deps.StatsAPI]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "178ed29fd5b2a2cfc3bd31c13375ae925623ff36"
uuid = "82ae8749-77ed-4fe6-ae5f-f523153014b0"
version = "1.8.0"

[[deps.StatsBase]]
deps = ["DataAPI", "DataStructures", "LinearAlgebra", "LogExpFunctions", "Missings", "Printf", "Random", "SortingAlgorithms", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "d1bf48bfcc554a3761a133fe3a9bb01488e06916"
uuid = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
version = "0.33.21"

[[deps.StatsFuns]]
deps = ["HypergeometricFunctions", "IrrationalConstants", "LogExpFunctions", "Reexport", "Rmath", "SpecialFunctions"]
git-tree-sha1 = "91f091a8716a6bb38417a6e6f274602a19aaa685"
uuid = "4c63d2b9-4356-54db-8cca-17b64c39e42c"
version = "1.5.2"
weakdeps = ["ChainRulesCore", "InverseFunctions"]

    [deps.StatsFuns.extensions]
    StatsFunsChainRulesCoreExt = "ChainRulesCore"
    StatsFunsInverseFunctionsExt = "InverseFunctions"

[[deps.StringManipulation]]
deps = ["PrecompileTools"]
git-tree-sha1 = "a3c1536470bf8c5e02096ad4853606d7c8f62721"
uuid = "892a3eda-7b42-436c-8928-eab12a02cf0e"
version = "0.4.2"

[[deps.StructArrays]]
deps = ["ConstructionBase", "DataAPI", "Tables"]
git-tree-sha1 = "a2c37d815bf00575332b7bd0389f771cb7987214"
uuid = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
version = "0.7.2"

    [deps.StructArrays.extensions]
    StructArraysAdaptExt = "Adapt"
    StructArraysGPUArraysCoreExt = ["GPUArraysCore", "KernelAbstractions"]
    StructArraysLinearAlgebraExt = "LinearAlgebra"
    StructArraysSparseArraysExt = "SparseArrays"
    StructArraysStaticArraysExt = "StaticArrays"

    [deps.StructArrays.weakdeps]
    Adapt = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
    GPUArraysCore = "46192b85-c4d5-4398-a991-12ede77f4527"
    KernelAbstractions = "63c18a36-062a-441e-b654-da1e3ab1ce7c"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"

[[deps.StyledStrings]]
uuid = "f489334b-da3d-4c2e-b8f0-e476e12c162b"
version = "1.11.0"

[[deps.SuiteSparse]]
deps = ["Libdl", "LinearAlgebra", "Serialization", "SparseArrays"]
uuid = "4607b0f0-06f3-5cda-b6b1-a6196a1729e9"

[[deps.SuiteSparse_jll]]
deps = ["Artifacts", "Libdl", "libblastrampoline_jll"]
uuid = "bea87d4a-7f5b-5778-9afe-8cc45184846c"
version = "7.8.3+2"

[[deps.TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
version = "1.0.3"

[[deps.TableTraits]]
deps = ["IteratorInterfaceExtensions"]
git-tree-sha1 = "c06b2f539df1c6efa794486abfb6ed2022561a39"
uuid = "3783bdb8-4a98-5b6b-af9a-565f29a5fe9c"
version = "1.0.1"

[[deps.Tables]]
deps = ["DataAPI", "DataValueInterfaces", "IteratorInterfaceExtensions", "OrderedCollections", "TableTraits"]
git-tree-sha1 = "f2c1efbc8f3a609aadf318094f8fc5204bdaf344"
uuid = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"
version = "1.12.1"

[[deps.Tar]]
deps = ["ArgTools", "SHA"]
uuid = "a4e569a6-e804-4fa4-b0f3-eef7a1d5b13e"
version = "1.10.0"

[[deps.TensorCore]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "1feb45f88d133a655e001435632f019a9a1bcdb6"
uuid = "62fd8b95-f654-4bbd-a8a5-9c27f68ccd50"
version = "0.1.1"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
version = "1.11.0"

[[deps.TiffImages]]
deps = ["ColorTypes", "DataStructures", "DocStringExtensions", "FileIO", "FixedPointNumbers", "IndirectArrays", "Inflate", "Mmap", "OffsetArrays", "PkgVersion", "PrecompileTools", "ProgressMeter", "SIMD", "UUIDs"]
git-tree-sha1 = "98b9352a24cb6a2066f9ababcc6802de9aed8ad8"
uuid = "731e570b-9d59-4bfa-96dc-6df516fadf69"
version = "0.11.6"

[[deps.TikzGraphs]]
deps = ["Graphs", "LaTeXStrings", "TikzPictures"]
git-tree-sha1 = "e8f41ed9a2cabf6699d9906c195bab1f773d4ca7"
uuid = "b4f28e30-c73f-5eaf-a395-8a9db949a742"
version = "1.4.0"

[[deps.TikzPictures]]
deps = ["LaTeXStrings", "Poppler_jll", "tectonic_jll"]
git-tree-sha1 = "875854f63fbe215b554390efd249bfbef1418c31"
uuid = "37f6aa50-8035-52d0-81c2-5a1d08754b2d"
version = "3.5.1"

[[deps.TranscodingStreams]]
git-tree-sha1 = "0c45878dcfdcfa8480052b6ab162cdd138781742"
uuid = "3bb67fe8-82b1-5028-8e26-92a6c54297fa"
version = "0.11.3"

[[deps.Tricks]]
git-tree-sha1 = "311349fd1c93a31f783f977a71e8b062a57d4101"
uuid = "410a4b4d-49e4-4fbc-ab6d-cb71b17b3775"
version = "0.1.13"

[[deps.TriplotBase]]
git-tree-sha1 = "4d4ed7f294cda19382ff7de4c137d24d16adc89b"
uuid = "981d1d27-644d-49a2-9326-4793e63143c3"
version = "0.1.0"

[[deps.URIs]]
git-tree-sha1 = "bef26fb046d031353ef97a82e3fdb6afe7f21b1a"
uuid = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"
version = "1.6.1"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"
version = "1.11.0"

[[deps.UnPack]]
git-tree-sha1 = "387c1f73762231e86e0c9c5443ce3b4a0a9a0c2b"
uuid = "3a884ed6-31ef-47d7-9d2a-63182c4928ed"
version = "1.0.2"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"
version = "1.11.0"

[[deps.UnicodeFun]]
deps = ["REPL"]
git-tree-sha1 = "53915e50200959667e78a92a418594b428dffddf"
uuid = "1cfade01-22cf-5700-b092-accc4b62d6e1"
version = "0.4.1"

[[deps.Unitful]]
deps = ["Dates", "LinearAlgebra", "Random"]
git-tree-sha1 = "57e1b2c9de4bd6f40ecb9de4ac1797b81970d008"
uuid = "1986cc42-f94f-5a68-af5c-568840ba703d"
version = "1.28.0"

    [deps.Unitful.extensions]
    ConstructionBaseUnitfulExt = "ConstructionBase"
    ForwardDiffExt = "ForwardDiff"
    InverseFunctionsUnitfulExt = "InverseFunctions"
    LatexifyExt = ["Latexify", "LaTeXStrings"]
    NaNMathExt = "NaNMath"
    PrintfExt = "Printf"

    [deps.Unitful.weakdeps]
    ConstructionBase = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"
    LaTeXStrings = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
    Latexify = "23fbe1c1-3f47-55db-b15f-69d7ec21a316"
    NaNMath = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
    Printf = "de0858da-6303-5e67-8744-51eddeeeb8d7"

[[deps.WeakRefStrings]]
deps = ["DataAPI", "InlineStrings", "Parsers"]
git-tree-sha1 = "b1be2855ed9ed8eac54e5caff2afcdb442d52c23"
uuid = "ea10d353-3f73-51f8-a26c-33c1cb351aa5"
version = "1.4.2"

[[deps.WebP]]
deps = ["CEnum", "ColorTypes", "FileIO", "FixedPointNumbers", "ImageCore", "libwebp_jll"]
git-tree-sha1 = "aa1ca3c47f119fbdae8770c29820e5e6119b83f2"
uuid = "e3aaa7dc-3e4b-44e0-be63-ffb868ccd7c1"
version = "0.1.3"

[[deps.WoodburyMatrices]]
deps = ["LinearAlgebra", "SparseArrays"]
git-tree-sha1 = "248a7031b3da79a127f14e5dc5f417e26f9f6db7"
uuid = "efce3f68-66dc-5838-9240-27a6d6f5f9b6"
version = "1.1.0"

[[deps.WorkerUtilities]]
git-tree-sha1 = "cd1659ba0d57b71a464a29e64dbc67cfe83d54e7"
uuid = "76eceee3-57b5-4d4a-8e66-0e911cebbf60"
version = "1.6.1"

[[deps.XML2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libiconv_jll", "Zlib_jll"]
git-tree-sha1 = "80d3930c6347cfce7ccf96bd3bafdf079d9c0390"
uuid = "02c8fc9c-b97f-50b9-bbe4-9be30ff0a78a"
version = "2.13.9+0"

[[deps.XZ_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "9cce64c0fdd1960b597ba7ecda2950b5ed957438"
uuid = "ffd25f8a-64ca-5728-b0f7-c24cf3aae800"
version = "5.8.2+0"

[[deps.Xorg_libX11_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll", "Xorg_xtrans_jll"]
git-tree-sha1 = "b5899b25d17bf1889d25906fb9deed5da0c15b3b"
uuid = "4f6342f7-b3d2-589e-9d20-edeb45f2b2bc"
version = "1.8.12+0"

[[deps.Xorg_libXau_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "aa1261ebbac3ccc8d16558ae6799524c450ed16b"
uuid = "0c0b7dd1-d40b-584c-a123-a41640f87eec"
version = "1.0.13+0"

[[deps.Xorg_libXdmcp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "52858d64353db33a56e13c341d7bf44cd0d7b309"
uuid = "a3789734-cfe1-5b06-b2d0-1dd0d9d62d05"
version = "1.1.6+0"

[[deps.Xorg_libXext_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "a4c0ee07ad36bf8bbce1c3bb52d21fb1e0b987fb"
uuid = "1082639a-0dae-5f34-9b06-72781eeb8cb3"
version = "1.3.7+0"

[[deps.Xorg_libXrender_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "7ed9347888fac59a618302ee38216dd0379c480d"
uuid = "ea2f1a96-1ddc-540d-b46f-429655e07cfa"
version = "0.9.12+0"

[[deps.Xorg_libxcb_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXau_jll", "Xorg_libXdmcp_jll"]
git-tree-sha1 = "bfcaf7ec088eaba362093393fe11aa141fa15422"
uuid = "c7cfdc94-dc32-55de-ac96-5a1b8d977c5b"
version = "1.17.1+0"

[[deps.Xorg_xtrans_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a63799ff68005991f9d9491b6e95bd3478d783cb"
uuid = "c5fb5394-a638-5e4d-96e5-b29de1b5cf10"
version = "1.6.0+0"

[[deps.Zlib_jll]]
deps = ["Libdl"]
uuid = "83775a58-1f1d-513f-b197-d71354ab007a"
version = "1.3.1+2"

[[deps.Zstd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "446b23e73536f84e8037f5dce465e92275f6a308"
uuid = "3161d3a3-bdf6-5164-811a-617609db77b4"
version = "1.5.7+1"

[[deps.isoband_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "51b5eeb3f98367157a7a12a1fb0aa5328946c03c"
uuid = "9a68df92-36a6-505f-a73e-abb412b6bfb4"
version = "0.2.3+0"

[[deps.libaom_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "371cc681c00a3ccc3fbc5c0fb91f58ba9bec1ecf"
uuid = "a4ae2306-e953-59d6-aa16-d00cac43593b"
version = "3.13.1+0"

[[deps.libass_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl", "Pkg", "Zlib_jll"]
git-tree-sha1 = "5982a94fcba20f02f42ace44b9894ee2b140fe47"
uuid = "0ac62f75-1d6f-5e53-bd7c-93b484bb37c0"
version = "0.15.1+0"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.15.0+0"

[[deps.libfdk_aac_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "646634dd19587a56ee2f1199563ec056c5f228df"
uuid = "f638f0a6-7fb0-5443-88ba-1cc74229b280"
version = "2.0.4+0"

[[deps.libpng_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "6ab498eaf50e0495f89e7a5b582816e2efb95f64"
uuid = "b53b4c65-9356-5827-b1ea-8c7a1a84506f"
version = "1.6.54+0"

[[deps.libsixel_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "Libdl", "libpng_jll"]
git-tree-sha1 = "c1733e347283df07689d71d61e14be986e49e47a"
uuid = "075b6546-f08a-558a-be8f-8157d0f608a5"
version = "1.10.5+0"

[[deps.libvorbis_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Ogg_jll"]
git-tree-sha1 = "11e1772e7f3cc987e9d3de991dd4f6b2602663a5"
uuid = "f27f6e37-5d2b-51aa-960f-b287f2bc3b7a"
version = "1.3.8+0"

[[deps.libwebp_jll]]
deps = ["Artifacts", "Giflib_jll", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Libglvnd_jll", "Libtiff_jll", "libpng_jll"]
git-tree-sha1 = "4e4282c4d846e11dce56d74fa8040130b7a95cb3"
uuid = "c5f90fcd-3b7e-5836-afba-fc50a0988cb2"
version = "1.6.0+0"

[[deps.nghttp2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850ede-7688-5339-a07c-302acd2aaf8d"
version = "1.64.0+1"

[[deps.p7zip_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "3f19e933-33d8-53b3-aaab-bd5110c3b7a0"
version = "17.7.0+0"

[[deps.tectonic_jll]]
deps = ["Artifacts", "Fontconfig_jll", "FreeType2_jll", "Graphite2_jll", "HarfBuzz_ICU_jll", "HarfBuzz_jll", "ICU_jll", "JLLWrappers", "Libdl", "OpenSSL_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "b62c5dcf5d80a82e40d58b908b8eca27a54f215b"
uuid = "d7dd28d6-a5e6-559c-9131-7eb760cdacc5"
version = "0.15.0+0"

[[deps.x264_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "14cc7083fc6dff3cc44f2bc435ee96d06ed79aa7"
uuid = "1270edf5-f2f9-52d2-97e9-ab00b5d0237a"
version = "10164.0.1+0"

[[deps.x265_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "dcc541bb19ed5b0ede95581fb2e41ecf179527d2"
uuid = "dfaa095f-4041-5dcd-9319-2fabd8486b76"
version = "3.6.0+0"
"""

# ╔═╡ Cell order:
# ╠═22d2f3c6-4e4a-48df-a3e1-258f112ec4c5
# ╠═a98b90ea-4a0d-11f1-8c42-c1f6faf7ac11
# ╠═df76c86d-c482-47aa-a4c4-b09717f4498e
# ╠═94ecdc00-d94a-4c15-bab7-37e18321dd62
# ╠═0fcc6664-2b52-4951-8ba0-5548ca1a4fda
# ╠═f8828dcf-9040-4f5a-ac57-c484d302069d
# ╠═46f62ae2-081f-4dc2-ad07-84eaa66a3704
# ╠═87449652-d96f-4121-93ac-c924b6bee756
# ╠═305087b2-a261-49fd-ba74-79a33befb1e3
# ╠═87c52548-6f12-4c95-b706-2d146e25597c
# ╠═4e60fa49-6e04-411d-b0aa-1a5b53d6e844
# ╠═a872c079-ad04-445d-ab35-b1a61da97bea
# ╠═e0127562-ff76-4c36-aa20-141f99c9bcaf
# ╠═724adf79-7d88-4a5a-a3f6-22d8648ff51b
# ╠═220677b4-8992-441b-b639-81bda332bcb3
# ╠═a71282c6-3d25-4fe9-a084-a759702d0ff4
# ╠═46ae5582-4b46-4221-9c95-d2621ff3653a
# ╠═520eba08-52cb-4817-835c-d6ed5cc18dc1
# ╠═82458ce2-c6e7-485f-beca-1025cadbf76c
# ╠═811248c0-5cbb-4fda-b45d-2c32ed47c580
# ╠═d08e8aa6-6347-492b-b969-46f5c2ea1f27
# ╠═3386d175-d9e7-4f18-bdc1-633ce6217992
# ╠═72f97929-6804-4356-928a-9005eb5fe5f5
# ╠═d79f7456-e7ff-4ca2-8118-2d353f8f6c0c
# ╠═023f1c4b-3602-41f6-a0df-ac9549b1f8a4
# ╠═33654616-2ca4-4236-b2bb-7a29bad1ce79
# ╠═7ec43d36-ccf8-478c-b607-fdc562890407
# ╠═d59a68c2-22b7-47e4-91f8-daf5be650408
# ╠═c9d9dd9f-b710-413d-a852-9be680083b13
# ╠═9d3d9af6-5102-4503-8ccc-fc4a96374269
# ╠═4ebf4fae-3987-4d6d-ac3d-7b3e2bd09ba0
# ╠═ac5bb395-2381-4972-a07c-e59a450c6a45
# ╠═fa44acaf-56bc-42ce-8150-81e4be01eafd
# ╠═c2fc1adf-16da-48ec-bfc4-22fa874b3c3a
# ╠═d0373d27-32bd-490e-996c-04d33ea74ef0
# ╠═b9537476-bbdb-431b-acbc-e169a447c736
# ╠═c19692c2-41cd-4f3a-add6-16e53b55a9ae
# ╠═b379123d-0aa9-4bca-8fd4-fc9d2281d925
# ╠═f4101f4f-e12a-408e-8412-d8d9502f9497
# ╠═5e6e81de-acc8-4574-9af7-7d8a251e5e1b
# ╠═8a87e3bd-0211-4eb0-8507-0f9a2f867727
# ╠═4e3de4ab-a742-4715-96a5-656ab9eb1c0d
# ╠═ff948521-f5da-48f4-a59d-af82725a361b
# ╠═d92299f6-80a6-4dd7-afe2-1dd9162c0303
# ╠═1db5dc76-6758-4542-b5da-9edd12c56b3f
# ╠═e1e3759e-bfb3-4027-b6f8-80b8ebe27809
# ╠═710f16a0-6fd8-45cb-9204-43618874f037
# ╠═211eba49-94d9-47c4-bdb5-a351752f800d
# ╠═bdf1cbd4-2fac-4002-9ec4-0846f0b7bb09
# ╠═8cc8af5c-4cca-438c-88ca-2f248d60e5d8
# ╠═b66ce232-45bf-434f-a3cb-ca4c695cab8b
# ╠═102a5b83-96b8-4715-8804-f61c745994a4
# ╠═d64e55dc-bb04-42a3-a3cc-c3072c196838
# ╠═5342b260-46d0-4158-a1e5-dbf7608c3bd6
# ╠═de68eb17-a665-4fc3-b7f5-839b33d9001a
# ╠═2120d41d-43c1-4b49-a702-6d423d4f38f6
# ╠═8926468c-bc45-43dc-b15f-37c31d2d087f
# ╠═8a3c5790-c59a-41e3-8ef8-350e8fd68f50
# ╠═1a53fcf1-04e1-44d5-89b8-0e6b178ea645
# ╠═e22e00bd-765a-4f2a-94f6-227d40280856
# ╠═6665202f-f276-463f-af17-2d243d03fb05
# ╠═83802635-4f5d-42e1-b752-9d5e3687d312
# ╠═ab0e10a8-34a8-4cc5-80c7-1c44610074d2
# ╠═0752aa3a-b1df-41d3-8c5d-9fc2b21c51c3
# ╠═9814c3f6-9095-4db3-adab-6dc270569e1f
# ╠═ea879a0b-315e-4a12-84ec-51894e904852
# ╠═beb8cb79-b4ec-458e-83d1-8f30a2dce796
# ╠═b3d57e9e-692a-4000-a810-eb969bb00fd1
# ╠═8303c6d0-4dba-48fc-b8f7-61225d739f63
# ╠═136943dc-2d78-447c-9cd0-26434155033e
# ╠═d61016a8-24d2-4287-8ffd-dcae8298b7f3
# ╠═2fa6ef5b-c028-4f57-9f8b-8c6f49b411b4
# ╠═c9021c8a-f209-4a00-b40d-e5b2d552cd93
# ╠═b9ecd535-bb6f-4318-afc3-65b1f24e7f6e
# ╠═718d97d0-fa32-4ca6-ab00-d85296acf049
# ╠═90e311d6-816d-4950-9eb5-572ce5775e42
# ╠═aacf6ea7-f537-4c13-a9e7-82450d6151d8
# ╠═826aa058-394f-4379-938d-5774823a9625
# ╠═ebe4e0a1-d7d7-44d8-aaad-d7faf2bb86f1
# ╠═24abce8c-16c1-4d3f-9e8d-f4e1aff38b1d
# ╠═cc81eb9b-c7e5-4e62-866c-0735664b182f
# ╠═5437ea31-f4b7-4a8c-aa4b-26268f6620b1
# ╠═82094b8d-9832-4857-a008-5f08a67a99c7
# ╠═af39a002-5987-4ad2-8553-5c5d1bc56e41
# ╠═c2df62bd-6b4e-4670-954d-75338cf36725
# ╠═8db04bf8-35d0-42d4-b96c-70c17dec9d11
# ╠═4d802b5d-a888-496e-9082-0d10ea2c4d43
# ╠═a8682099-52eb-4636-a980-d7eed18e3489
# ╠═fb6f137c-8423-470c-831a-f5b5ce45ec77
# ╠═a4f2abeb-4179-47bf-9fef-e4b94a15169c
# ╠═470bd3cf-35b6-4ca9-a823-e24ab1fffe48
# ╟─9fba35ed-5f8b-4d27-adb8-46038a196312
# ╠═72d79293-0e1e-46e4-b257-68a9e3bc37fd
# ╠═ff8c6f8b-7f07-4f36-acb4-c9cb5bcdaf27
# ╟─2e4f487a-ab26-4ea7-bb41-0e6437800cb5
# ╠═477e5c2a-0e10-40d6-8c1a-8aeea7cc5cc1
# ╠═7de518ac-f27a-4046-8b60-15edd0a45639
# ╠═5e6511a3-0bfa-43de-b1d2-3019dcd9238c
# ╠═377f0385-8e08-49ce-a40a-3e3850ef5219
# ╠═8d26a95a-6d19-4227-961d-750e1bcc0dec
# ╠═9724852d-ffc2-43b7-84d8-7f2183f29c1b
# ╠═a1f81875-99f8-4676-bf2a-e8ee0cea988f
# ╠═27f48362-65cc-4136-be6e-fc5b91e91b3e
# ╠═55ab2904-d913-459b-894b-f6b85d996652
# ╠═2f78ba96-e4d0-4114-9464-24b889f8e71c
# ╠═ec3a901f-9271-4d40-80ab-dbf1c521f657
# ╠═fe1993b1-9f22-48bc-91c8-4859874870f3
# ╠═736a0e08-bd26-47ca-86b9-d964102b874c
# ╠═e19a04aa-055e-4420-85f6-4661d89fcdba
# ╠═620c4c3b-4e12-4237-8107-ca46d0a2a0eb
# ╠═ea3645cd-688a-45d8-975f-77e691b0e8cd
# ╠═514e776a-656f-4ce8-8f12-aa936b93d6a4
# ╠═ee3292ee-acb8-46d0-af08-0dc42456666e
# ╠═2ec1a69f-f807-4fc1-b7b6-09a36268d0c7
# ╠═a89611ba-53c5-45c2-b863-dd23388ac480
# ╠═a8ae1f7a-0bfc-4c61-a84b-81d0d498462a
# ╠═5d421500-7a4f-4028-8010-862b2070f26c
# ╠═ea90cbb2-11e9-45f9-8932-00c3e837d95e
# ╠═a1a5367a-3721-48c9-9868-c919af800aed
# ╠═3084200d-33a6-47da-bced-bdf5f40fc8ab
# ╠═afdc9d28-9b4d-4c80-bbae-24bf36e51bb9
# ╠═5e798930-f1b0-45a4-975f-fdbe7340b215
# ╠═2fb338bc-6e6d-4152-baa9-fb5744f863ac
# ╠═b8301e69-1a6d-4a29-bd09-94f94f31188d
# ╠═bc683777-fe4c-41ff-a21a-629f0466ea9b
# ╠═cc8840cd-99b7-4eda-bca7-d50b9dec4ece
# ╠═2d66bcbc-7d61-4af8-ba34-dd3b7c762c12
# ╠═9a014e33-5a3c-4fc3-9abd-133786181a84
# ╠═9613ed78-53ea-493e-84ca-1c2816dfeea5
# ╠═5f86d347-91b1-4704-be1e-fccee28c215b
# ╠═5312c91e-c30d-4e45-b24e-8e4cee3718f0
# ╠═85d4e04c-b02f-45f5-ab1c-0bead6ed196a
# ╠═e8f630ef-d0c2-40ad-9cee-47e7f6ebf523
# ╠═2ccd1862-1f13-4a8e-9b74-077e4255a5c7
# ╠═aca25ac3-423f-48c5-87d3-ef6430258b34
# ╠═c9340b67-b10e-42c6-a00e-b3d5fd33bdc0
# ╠═04179531-909d-4340-9b83-b9cbda9ceeb0
# ╠═7ef37953-3e03-449a-b468-2e89d45482ba
# ╠═8f44cbd6-c039-4038-a07e-26d2fde1882e
# ╠═f66ee724-a2b6-4070-9da9-b3e69dfeae3f
# ╠═0d9a1093-91a9-456f-b0fb-7b54eaeda7de
# ╠═bfdf6b9d-b2ff-4392-8fc6-d5647aff1b22
# ╠═c73aaa5b-7c72-4bfe-bb65-d7f0be225436
# ╠═204aa54c-94d6-4ab6-a27f-563899852aee
# ╠═ee5dbea4-271b-48aa-a9a1-eac24017ac0c
# ╠═813a6350-0257-4d52-884b-2ba80055bc44
# ╠═aa37a39b-c5ee-44a8-ba83-a85b2c87e79f
# ╠═e22ad005-8a04-457a-87a0-9901152b7bc7
# ╠═fc1adcca-7efc-4a1d-8cc1-ade01bb55d55
# ╠═66ecdb7d-0a2e-4f33-8099-34680889adcb
# ╠═f0ee61c6-7c9f-419a-9228-34e950a86a86
# ╠═b4020b49-a058-43db-9045-24312b1635aa
# ╠═5e40f542-0469-43b2-9d76-f3bb4d3ada26
# ╠═75c6ddb5-a64d-48bc-b623-6443e68df4f6
# ╠═7917bb97-f6f2-4ca5-8f4a-9f2a197f0388
# ╠═c525f898-9d9a-4806-a17e-52a5cf681801
# ╠═9fdf6e86-cfd3-471d-9c84-e1c3033116fc
# ╠═44675b2d-5361-4597-b65b-7408dab03228
# ╠═b8f84cb1-563e-4758-932d-464b4816a31f
# ╠═85a6b212-44f1-406a-9d18-084285cd70ef
# ╠═d96fdcef-ba2d-4914-9617-fae5f44d0acb
# ╠═89a672f9-78f6-4785-a774-ee947b149f40
# ╠═8f9a262f-813e-403c-bdc5-cbfd2bbfbda0
# ╠═791e669c-dd73-4254-a8e7-852e913bdb13
# ╠═9f522ca1-0db1-4dfb-972b-4a0411f76dd8
# ╠═7ee2dec3-4500-4200-9b82-635b85f7043e
# ╠═b5ec4d90-c736-4e22-b9d6-a5e518d666fc
# ╠═811d518b-ade9-4fd5-845f-6f38ababf29b
# ╠═23f58d39-04e9-4f5d-9374-a3ce04b71c84
# ╠═adce8b3d-eb5d-488b-b2cf-66f4ba97b144
# ╠═181b16d6-ffcf-4a39-8748-f21efb06078e
# ╠═dd59b858-48f7-4aca-b64c-da727de7db0e
# ╠═4aeb9e73-0fd4-4553-8b5c-b312bdd3f915
# ╠═f007a12d-9e24-463b-9b1f-ec20eb502bb8
# ╠═18ddfb6a-73e2-4878-9fbf-e7a237072892
# ╠═e4bc74d0-d908-4603-9283-0b02f324720d
# ╠═5cf6e16e-ee30-4160-b72e-5a571865887b
# ╠═134e0c12-779a-47b2-96e9-59f6c82e6bb6
# ╠═50bd0769-f522-46ad-8695-57ba676d7554
# ╠═b1f4e25f-d402-4f64-91a0-cb78fd1a0fcd
# ╠═2106797d-209a-42fd-beb4-352656d4e611
# ╠═4675d9c5-2496-4004-bd97-ad29cee63cd1
# ╠═72d66544-ba86-4373-ba2f-600fb697d336
# ╠═91f599ba-de2c-4d52-826d-98f4a4605590
# ╠═77d9ff7b-a651-4e1f-9ac2-33d5778fe6a0
# ╠═aebb880d-25ec-4afe-b0b4-ab40fbbb6b02
# ╠═415d0839-e7fd-4662-9b65-85139c4f480e
# ╠═465fe2e7-9395-4680-bce9-d18349e8bcd2
# ╠═0b44b888-c4f1-4352-8144-f99344b3099f
# ╠═9aeff062-6e90-4036-9dfa-e3b009b553c1
# ╠═af33d38c-5872-405d-9a03-f335635e18c8
# ╠═c053e313-04b3-4ec5-a8c7-f81bbc98259f
# ╠═7c56580e-5f2d-438b-b918-832d1babb7e0
# ╠═888a0b92-932a-4519-aca3-4b088d2dadd1
# ╠═601b50c3-ff05-493e-8b8a-022d2574673b
# ╠═735619ed-0711-4957-b365-9cac096cb44e
# ╠═a8e34809-01d0-4bae-81c5-f2689996b27b
# ╠═f060891e-33b4-471f-98ea-8f2537feb640
# ╠═e0ce43e2-fb93-4479-a39b-5c5427c9f5d9
# ╠═0fa3610a-ace4-438a-ba3e-84a6d02d4d69
# ╠═d5205459-5eeb-48d3-a60c-60c442f23ef6
# ╠═62b1a014-67b5-4733-adb9-b13876043dd6
# ╠═5a4c515a-d232-4909-8b96-657f7934ccea
# ╠═7322516a-8c85-423d-ae0a-addb039f9c23
# ╠═79c74f4f-2c2a-4141-8686-cd6c526239db
# ╠═abc9663a-8ebd-44cf-bc0e-15a2b2ffcae6
# ╠═b1cdba7a-f925-42a3-93cc-fa3c974c2976
# ╠═cfb524f9-d7f0-476f-b537-42844971022b
# ╠═5754e3b0-9d43-4920-b315-d1884ea38a64
# ╠═e36da4bf-0583-4c42-a1e5-b953f2d19923
# ╠═6cf25d85-ab82-4aa0-a2c2-6ec1addfd7f7
# ╠═bde62075-2f9d-4794-8d0e-31d3dc89a03e
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
