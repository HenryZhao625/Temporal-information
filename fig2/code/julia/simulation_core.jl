# Shared fixation dynamics for the empirical and synthetic Fig. 2 simulations.
module EmpiricalCore
using Distributed, Printf, Dates, HDF5, LinearAlgebra, Statistics
LinearAlgebra.BLAS.set_num_threads(1)
export NetworkStructure, SnapshotSequence, RunConfig, GamePayoff, FixationResult,
    network_from_matrix, read_only_data, canonical_snapshot_stack,
    get_static_network, get_snapshot_sequence, validate_linear_fitness,
    calculate_fixation_probability, fixation_probability, mean_fixation_updates
    struct NetworkStructure
        neighbors::Vector{Vector{Int}}
        reverse_neighbors::Vector{Vector{Int}}
        degree::Vector{Int}
        adjacency::BitMatrix
    end

    struct SnapshotSequence
        snapshots::Vector{NetworkStructure}
    end

    Base.@kwdef struct RunConfig
        update_rule::Symbol
        payoff_mode::Symbol
        fitness_mode::Symbol
        num_repetitions::Int
        max_updates::Int
        selection_intensity::Float64
        cost::Float64
        progress_interval::Int
    end

    struct GamePayoff
        s1_n1::Float64
        s1_n0::Float64
        s0_n1::Float64
        s0_n0::Float64
    end

    struct FixationResult
        trials::Int64
        fixation::Int64
        extinction::Int64
        unresolved::Int64
        total_fixation_updates::Int64
    end

    const STATIC_NETWORK_CACHE = Dict{String,NetworkStructure}()
    const SNAPSHOT_SEQUENCE_CACHE = Dict{Tuple{String,String},SnapshotSequence}()
    function network_from_matrix(matrix::AbstractMatrix; label::String="network")
        n, m = size(matrix)
        n == m || error("$label must be square; got $(size(matrix)).")

        adjacency = falses(n, n)
        neighbors = [Int[] for _ in 1:n]
        reverse_neighbors = [Int[] for _ in 1:n]

        @inbounds for i in 1:n
            matrix[i, i] == 0 || error("$label has a self-loop at node $i.")
            for j in 1:n
                value = matrix[i, j]
                (value == 0 || value == 1) || error(
                    "$label must be binary; found $value at ($i,$j)."
                )
                if value != 0
                    adjacency[i, j] = true
                    push!(neighbors[i], j)
                    push!(reverse_neighbors[j], i)
                end
            end
        end

        adjacency == transpose(adjacency) || error("$label must be undirected/symmetric.")
        degree = length.(neighbors)
        return NetworkStructure(neighbors, reverse_neighbors, degree, adjacency)
    end

    function read_only_data(path::String)
        isfile(path) || error("H5 file not found: $path")
        return h5open(path, "r") do file
            names = sort!(String.(collect(keys(file))))
            names == ["data"] || error(
                "Expected /data as the only H5 dataset in $path; found $(join(names, ", "))."
            )
            read(file["data"])
        end
    end

    function canonical_snapshot_stack(raw, expected_n::Int, path::String)
        ndims(raw) == 3 || error("/data in $path must be 3-D; got $(size(raw)).")
        all(value -> value == 0 || value == 1, raw) || error("/data in $path is not binary.")

        if size(raw, 1) == expected_n && size(raw, 2) == expected_n
            stack = Array{UInt8}(undef, expected_n, expected_n, size(raw, 3))
            stack .= UInt8.(raw)
            return stack
        elseif size(raw, 2) == expected_n && size(raw, 3) == expected_n
            stack = Array{UInt8}(undef, expected_n, expected_n, size(raw, 1))
            @inbounds for snapshot_index in axes(raw, 1)
                stack[:, :, snapshot_index] .= UInt8.(@view raw[snapshot_index, :, :])
            end
            return stack
        end

        error(
            "Cannot identify node axes in /data size $(size(raw)) from $path; " *
            "expected (N,N,T) or (T,N,N), N=$expected_n."
        )
    end

    function load_static_network(path::String)
        raw = read_only_data(path)
        ndims(raw) == 2 || error("Static /data must be 2-D in $path; got $(size(raw)).")
        network = network_from_matrix(raw; label="static network $path")
        all(>(0), network.degree) || error("Static interaction network contains isolates.")
        return network
    end

    function get_static_network(path::String)
        return get!(STATIC_NETWORK_CACHE, path) do
            load_static_network(path)
        end
    end

    function load_snapshot_sequence(path::String, static_network::NetworkStructure)
        n = length(static_network.degree)
        stack = canonical_snapshot_stack(read_only_data(path), n, path)
        snapshots = Vector{NetworkStructure}(undef, size(stack, 3))

        @inbounds for snapshot_index in axes(stack, 3)
            snapshot = network_from_matrix(
                @view(stack[:, :, snapshot_index]);
                label="snapshot $snapshot_index in $path",
            )
            any(snapshot.adjacency .& .!static_network.adjacency) && error(
                "Snapshot $snapshot_index in $path is not a subgraph of the static network."
            )
            snapshots[snapshot_index] = snapshot
        end
        return SnapshotSequence(snapshots)
    end

    function get_snapshot_sequence(path::String, static_h5::String)
        key = (path, static_h5)
        return get!(SNAPSHOT_SEQUENCE_CACHE, key) do
            load_snapshot_sequence(path, get_static_network(static_h5))
        end
    end

    @inline function game_payoff(b::Float64, cost::Float64, direction::Symbol)
        if direction === :C
            # strategy 1 = rare C; strategy 0 = resident D
            return GamePayoff(b - cost, -cost, b, 0.0)
        elseif direction === :D
            # strategy 1 = rare D; strategy 0 = resident C
            return GamePayoff(0.0, b, -cost, b - cost)
        end
        error("Direction must be :C or :D; got $direction.")
    end

    @inline normalize_payoff(total::Float64, degree::Int, ::Val{:average}) =
        degree == 0 ? 0.0 : total / degree
    @inline normalize_payoff(total::Float64, degree::Int, ::Val{:accumulated}) = total

    @inline function payoff_of(
        node::Int,
        strategy::Vector{Int8},
        strategy1_neighbor_count::Vector{Int},
        game::GamePayoff,
        interaction_network::NetworkStructure,
        payoff_mode::Val,
    )
        q = strategy1_neighbor_count[node]
        degree = interaction_network.degree[node]
        total = if strategy[node] == 1
            q * game.s1_n1 + (degree - q) * game.s1_n0
        else
            q * game.s0_n1 + (degree - q) * game.s0_n0
        end
        return normalize_payoff(total, degree, payoff_mode)
    end

    @inline function assign_strategy!(
        focal::Int,
        new_strategy::Int8,
        strategy::Vector{Int8},
        strategy1_neighbor_count::Vector{Int},
        interaction_network::NetworkStructure,
    )
        old_strategy = strategy[focal]
        old_strategy == new_strategy && return 0

        difference = Int(new_strategy) - Int(old_strategy)
        strategy[focal] = new_strategy
        @inbounds for observer in interaction_network.reverse_neighbors[focal]
            strategy1_neighbor_count[observer] += difference
        end
        return difference
    end

    @inline function linear_probability_DB(
        candidates::Vector{Int},
        strategy::Vector{Int8},
        counts::Vector{Int},
        game::GamePayoff,
        interaction_network::NetworkStructure,
        payoff_mode::Val,
        intensity::Float64,
        ::Val{:linear},
    )
        fitness1 = 0.0
        fitness0 = 0.0
        @inbounds for candidate in candidates
            fitness = 1.0 + intensity * payoff_of(
                candidate, strategy, counts, game, interaction_network, payoff_mode
            )
            if strategy[candidate] == 1
                fitness1 += fitness
            else
                fitness0 += fitness
            end
        end
        return fitness1 / (fitness1 + fitness0)
    end

    @inline function exponential_probability_DB(
        candidates::Vector{Int},
        strategy::Vector{Int8},
        counts::Vector{Int},
        game::GamePayoff,
        interaction_network::NetworkStructure,
        payoff_mode::Val,
        intensity::Float64,
        ::Val{:exponential},
    )
        max_log_fitness = -Inf
        @inbounds for candidate in candidates
            max_log_fitness = max(
                max_log_fitness,
                intensity * payoff_of(
                    candidate, strategy, counts, game, interaction_network, payoff_mode
                ),
            )
        end

        fitness1 = 0.0
        fitness0 = 0.0
        @inbounds for candidate in candidates
            weight = exp(
                intensity * payoff_of(
                    candidate, strategy, counts, game, interaction_network, payoff_mode
                ) - max_log_fitness
            )
            if strategy[candidate] == 1
                fitness1 += weight
            else
                fitness0 += weight
            end
        end
        return fitness1 / (fitness1 + fitness0)
    end

    @inline function linear_probability_IM(
        focal::Int,
        candidates::Vector{Int},
        strategy::Vector{Int8},
        counts::Vector{Int},
        game::GamePayoff,
        interaction_network::NetworkStructure,
        payoff_mode::Val,
        intensity::Float64,
        ::Val{:linear},
    )
        focal_fitness = 1.0 + intensity * payoff_of(
            focal, strategy, counts, game, interaction_network, payoff_mode
        )
        fitness1 = strategy[focal] == 1 ? focal_fitness : 0.0
        fitness0 = strategy[focal] == 0 ? focal_fitness : 0.0

        @inbounds for candidate in candidates
            fitness = 1.0 + intensity * payoff_of(
                candidate, strategy, counts, game, interaction_network, payoff_mode
            )
            if strategy[candidate] == 1
                fitness1 += fitness
            else
                fitness0 += fitness
            end
        end
        return fitness1 / (fitness1 + fitness0)
    end

    @inline function exponential_probability_IM(
        focal::Int,
        candidates::Vector{Int},
        strategy::Vector{Int8},
        counts::Vector{Int},
        game::GamePayoff,
        interaction_network::NetworkStructure,
        payoff_mode::Val,
        intensity::Float64,
        ::Val{:exponential},
    )
        max_log_fitness = intensity * payoff_of(
            focal, strategy, counts, game, interaction_network, payoff_mode
        )
        @inbounds for candidate in candidates
            max_log_fitness = max(
                max_log_fitness,
                intensity * payoff_of(
                    candidate, strategy, counts, game, interaction_network, payoff_mode
                ),
            )
        end

        focal_weight = exp(
            intensity * payoff_of(
                focal, strategy, counts, game, interaction_network, payoff_mode
            ) - max_log_fitness
        )
        fitness1 = strategy[focal] == 1 ? focal_weight : 0.0
        fitness0 = strategy[focal] == 0 ? focal_weight : 0.0

        @inbounds for candidate in candidates
            weight = exp(
                intensity * payoff_of(
                    candidate, strategy, counts, game, interaction_network, payoff_mode
                ) - max_log_fitness
            )
            if strategy[candidate] == 1
                fitness1 += weight
            else
                fitness0 += weight
            end
        end
        return fitness1 / (fitness1 + fitness0)
    end

    @inline mixed_probability_DB(args...) = linear_probability_DB(args...)
    @inline function mixed_probability_DB(
        candidates,
        strategy,
        counts,
        game,
        interaction_network,
        payoff_mode,
        intensity,
        fitness_mode::Val{:exponential},
    )
        return exponential_probability_DB(
            candidates, strategy, counts, game, interaction_network,
            payoff_mode, intensity, fitness_mode,
        )
    end

    @inline mixed_probability_IM(args...) = linear_probability_IM(args...)
    @inline function mixed_probability_IM(
        focal,
        candidates,
        strategy,
        counts,
        game,
        interaction_network,
        payoff_mode,
        intensity,
        fitness_mode::Val{:exponential},
    )
        return exponential_probability_IM(
            focal, candidates, strategy, counts, game, interaction_network,
            payoff_mode, intensity, fitness_mode,
        )
    end

    @inline function strategy_update!(
        focal::Int,
        strategy::Vector{Int8},
        counts::Vector{Int},
        game::GamePayoff,
        interaction_network::NetworkStructure,
        learning_network::NetworkStructure,
        intensity::Float64,
        ::Val{:DB},
        payoff_mode::Val,
        fitness_mode::Val,
    )
        candidates = learning_network.neighbors[focal]
        degree = length(candidates)
        degree == 0 && return 0

        # Under DB, only neighbours compete to replace the uniformly selected
        # dead focal. If all candidates share a strategy, replacement is exact.
        first_strategy = strategy[candidates[1]]
        homogeneous = true
        @inbounds for index in 2:degree
            if strategy[candidates[index]] != first_strategy
                homogeneous = false
                break
            end
        end
        homogeneous && return assign_strategy!(
            focal, first_strategy, strategy, counts, interaction_network
        )

        if intensity == 0.0
            parent = candidates[rand(1:degree)]
            return assign_strategy!(
                focal, strategy[parent], strategy, counts, interaction_network
            )
        end

        probability_strategy1 = mixed_probability_DB(
            candidates, strategy, counts, game, interaction_network,
            payoff_mode, intensity, fitness_mode,
        )
        new_strategy = rand() < probability_strategy1 ? Int8(1) : Int8(0)
        return assign_strategy!(focal, new_strategy, strategy, counts, interaction_network)
    end

    @inline function strategy_update!(
        focal::Int,
        strategy::Vector{Int8},
        counts::Vector{Int},
        game::GamePayoff,
        interaction_network::NetworkStructure,
        learning_network::NetworkStructure,
        intensity::Float64,
        ::Val{:IM},
        payoff_mode::Val,
        fitness_mode::Val,
    )
        candidates = learning_network.neighbors[focal]
        degree = length(candidates)
        degree == 0 && return 0

        focal_strategy = strategy[focal]
        homogeneous = true
        @inbounds for candidate in candidates
            if strategy[candidate] != focal_strategy
                homogeneous = false
                break
            end
        end
        homogeneous && return 0

        if intensity == 0.0
            selected = rand(0:degree)
            new_strategy = selected == 0 ? focal_strategy : strategy[candidates[selected]]
            return assign_strategy!(
                focal, new_strategy, strategy, counts, interaction_network
            )
        end

        probability_strategy1 = mixed_probability_IM(
            focal, candidates, strategy, counts, game, interaction_network,
            payoff_mode, intensity, fitness_mode,
        )
        new_strategy = rand() < probability_strategy1 ? Int8(1) : Int8(0)
        return assign_strategy!(focal, new_strategy, strategy, counts, interaction_network)
    end

    function validate_linear_fitness(
        config::RunConfig,
        interaction_network::NetworkStructure,
        b::Float64,
    )
        config.fitness_mode === :linear || return
        b >= 0.0 || error("Linear-fitness runs require non-negative b values.")
        worst_payoff = config.payoff_mode === :average ?
            -config.cost : -config.cost * maximum(interaction_network.degree)
        minimum_fitness = 1.0 + config.selection_intensity * worst_payoff
        minimum_fitness > 0.0 || error(
            "Linear fitness can be non-positive: lower bound is $minimum_fitness."
        )
    end

    @inline function initialize_single_mutant!(
        strategy::Vector{Int8},
        counts::Vector{Int},
        interaction_network::NetworkStructure,
        mutant::Int,
    )
        strategy[mutant] = Int8(1)
        @inbounds for observer in interaction_network.reverse_neighbors[mutant]
            counts[observer] += 1
        end
    end

    function calculate_fixation_probability(
        config::RunConfig,
        interaction_network::NetworkStructure,
        sequence::SnapshotSequence,
        b::Float64,
        direction::Symbol,
        g::Int,
        job_label::String,
    )
        return calculate_fixation_probability_typed(
            config,
            interaction_network,
            sequence,
            b,
            direction,
            g,
            job_label,
            Val(config.update_rule),
            Val(config.payoff_mode),
            Val(config.fitness_mode),
        )
    end

    function calculate_fixation_probability_typed(
        config::RunConfig,
        interaction_network::NetworkStructure,
        sequence::SnapshotSequence,
        b::Float64,
        direction::Symbol,
        g::Int,
        job_label::String,
        update_rule::UpdateRule,
        payoff_mode::PayoffMode,
        fitness_mode::FitnessMode,
    ) where {
        UpdateRule<:Val,
        PayoffMode<:Val,
        FitnessMode<:Val,
    }
        g > 0 || error("g must be positive.")
        game = game_payoff(b, config.cost, direction)

        n = length(interaction_network.degree)
        n_snapshots = length(sequence.snapshots)
        n_snapshots > 0 || error("Snapshot sequence is empty.")
        strategy = zeros(Int8, n)
        strategy1_neighbor_count = zeros(Int, n)
        clean_zero_state = true

        fixation = Int64(0)
        extinction = Int64(0)
        unresolved = Int64(0)
        total_fixation_updates = Int64(0)

        for repetition in 1:config.num_repetitions
            if !clean_zero_state
                fill!(strategy, Int8(0))
                fill!(strategy1_neighbor_count, 0)
            end
            initialize_single_mutant!(
                strategy,
                strategy1_neighbor_count,
                interaction_network,
                rand(1:n),
            )

            mutant_count = 1
            snapshot_index = 1
            phase_remaining = g
            absorbed = false

            for update in 1:config.max_updates
                # Focal death/update is uniform over all N nodes. A focal that
                # is isolated in the current snapshot produces a null update.
                focal = rand(1:n)
                mutant_count += strategy_update!(
                    focal,
                    strategy,
                    strategy1_neighbor_count,
                    game,
                    interaction_network,
                    sequence.snapshots[snapshot_index],
                    config.selection_intensity,
                    update_rule,
                    payoff_mode,
                    fitness_mode,
                )

                if mutant_count == n
                    fixation += 1
                    total_fixation_updates += update
                    absorbed = true
                    break
                elseif mutant_count == 0
                    extinction += 1
                    absorbed = true
                    break
                end

                # Every attempted update advances temporal time, including a
                # deterministic replacement or an isolated-focal null update.
                phase_remaining -= 1
                if phase_remaining == 0
                    snapshot_index = snapshot_index == n_snapshots ? 1 : snapshot_index + 1
                    phase_remaining = g
                end
            end

            !absorbed && (unresolved += 1)
            clean_zero_state = mutant_count == 0

            if config.progress_interval > 0 && repetition % config.progress_interval == 0
                println(
                    "[worker $(myid()) | $job_label] completed $repetition / " *
                    "$(config.num_repetitions) trials"
                )
                flush(stdout)
            end
        end

        return FixationResult(
            config.num_repetitions,
            fixation,
            extinction,
            unresolved,
            total_fixation_updates,
        )
    end

    @inline fixation_probability(result::FixationResult) = result.fixation / result.trials
    @inline mean_fixation_updates(result::FixationResult) =
        result.fixation > 0 ? result.total_fixation_updates / result.fixation : NaN

end # module EmpiricalCore
