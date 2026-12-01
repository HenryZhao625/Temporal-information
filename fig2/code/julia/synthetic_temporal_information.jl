using Distributed, Dates, DelimitedFiles, Printf, SHA, JLD2, Statistics

###############################################################################
# Simulation settings for Fig. 2C.
###############################################################################
const FIGURE_DIR = normpath(joinpath(@__DIR__, "..", ".."))
const INPUT_DIR = joinpath(FIGURE_DIR, "data", "synthetic")
network_list = ["RRG_N100_k12"]
p_list = [0.2, 0.3, 0.35, 0.5]
g_list = [10000]
runStaticInput = true               # use L = I for the static baseline

numRepetitionInput = 100_000_000    # total trials per b/c point and invasion direction
numGenerationInput = 100_000_000    # attempted single-node updates per trial
selectionIntensityInput = 0.01
TTvalue = 1.0                       # cost c
theta = 0                          # death–birth without self-learning
synchronous = false                # payoff on the fixed interaction network

SSDistance = 0.4                    # half-width around round(estimated_bcr; digits=1)
SSGap = 0.1                         # nine simulated b/c points per condition
const NUM_BATCHES = 2
numWorkers = max(Sys.CPU_THREADS - 1, 1)
progressInterval = 5_000_000
resultFolder = joinpath(FIGURE_DIR, "results", "synthetic")

if !isdefined(Main, :EmpiricalCore)
    include(joinpath(@__DIR__, "simulation_core.jl"))
end
using .EmpiricalCore

sha_file(path) = open(io -> bytes2hex(sha256(io)), path, "r")

function atomic_save(path, record)
    mkpath(dirname(path))
    temporary, io = mktemp(dirname(path); cleanup=false)
    close(io)
    try
        jldsave(temporary; record)
        mv(temporary, path; force=true)
    finally
        isfile(temporary) && rm(temporary)
    end
end

function read_table(path)
    isfile(path) || error("缺少输入表：$path")
    table, header = readdlm(path, '\t', Any; header=true)
    columns = Dict(string(header[i]) => i for i in eachindex(header))
    return table, columns
end

read_input_parameters() = read_table(joinpath(INPUT_DIR, "inputparameters.tsv"))

function read_network_catalog(parameters=read_input_parameters())
    table, columns = parameters
    catalog = Dict{String,NamedTuple}()
    for row in axes(table, 1)
        value(name) = table[row, columns[name]]
        string(value("learning_mode")) == "static" || continue
        network = string(value("network"))
        haskey(catalog, network) && error("静态参数行重复：$network")
        catalog[network] = (; family=string(value("family")), N=Int(value("N")),
            k=Float64(value("k")), static_file=string(value("static_file")),
            static_sha=string(value("static_sha256")),
            estimated_bcr=Float64(value("estimated_bcr")))
    end
    return catalog
end

function construct_static_network(networkType; catalog=read_network_catalog())
    haskey(catalog, networkType) || error("No catalog entry for $networkType")
    filePath = joinpath(INPUT_DIR, "base_networks", catalog[networkType].static_file)
    sha_file(filePath) == catalog[networkType].static_sha || error("Base network SHA-256 mismatch: $filePath")
    return get_static_network(filePath), filePath
end

function connected(adjacency)
    seen = falses(size(adjacency, 1)); seen[1] = true
    queue = [1]
    for node in queue
        for neighbor in findall(@view adjacency[node, :])
            if !seen[neighbor]
                seen[neighbor] = true
                push!(queue, neighbor)
            end
        end
    end
    return all(seen)
end

function prepare_tasks(networkTypes, probabilities, intervals, distance, gap, cost,
                       outputFolder; runStatic=runStaticInput)
    parameters = read_input_parameters()
    table, columns = parameters
    catalog = read_network_catalog(parameters)
    ids = networkTypes
    length(unique(ids)) == length(ids) || error("network_list 不能重复指向同一底层网络")
    length(unique(probabilities)) == length(probabilities) || error("p_list 不能重复")
    length(unique(intervals)) == length(intervals) || error("g_list 不能重复")
    all(g -> g isa Integer && g > 0, intervals) || error("g 必须是正整数，单位为单节点更新尝试")
    all(p -> isfinite(p) && 0 < p <= 1, probabilities) || error("要求 0<p<=1")
    core_sha = sha_file(joinpath(@__DIR__, "simulation_core.jl"))
    driver_sha = sha_file(@__FILE__)
    temporal_tasks, static_tasks = NamedTuple[], NamedTuple[]
    for networkType in ids
        networkStructure, static_h5 = construct_static_network(networkType; catalog)
        spec = catalog[networkType]
        length(networkStructure.degree) == spec.N || error("底层 N 与索引不一致：$networkType")
        isapprox(mean(networkStructure.degree), spec.k; atol=1e-12) || error("底层平均度与 k 不一致")
        connected(networkStructure.adjacency) || error("底层图必须连通")
        spec.family != "RRG" || all(==(spec.k), networkStructure.degree) || error("RRG 度数不一致")
        isfinite(spec.estimated_bcr) && spec.estimated_bcr > 0 || error("无效的静态 estimated_bcr：$networkType")
        for p in probabilities, g in intervals
            matching = findall(i -> string(table[i, columns["network"]]) == networkType &&
                string(table[i, columns["learning_mode"]]) == "temporal" &&
                isapprox(Float64(table[i, columns["p"]]), p; rtol=1e-12) &&
                Int(table[i, columns["g"]]) == g, axes(table, 1))
            length(matching) == 1 || error("参数表没有唯一的时序匹配：$networkType p=$p g=$g")
            row = first(matching)
            value(name) = table[row, columns[name]]
            estimated_bcr = Float64(value("estimated_bcr"))
            isfinite(estimated_bcr) && estimated_bcr > 0 || error("无效的时序 estimated_bcr：$networkType p=$p g=$g")
            Int(value("N")) == spec.N && Float64(value("k")) == spec.k &&
                string(value("family")) == spec.family || error("参数表的网络类型或 N/k 不一致")
            string(value("static_file")) == spec.static_file &&
                string(value("static_sha256")) == spec.static_sha || error("参数表指向不同的底层网络")
            temporal_h5 = joinpath(INPUT_DIR, "snapshots", string(value("temporal_file")))
            temporal_sha = sha_file(temporal_h5)
            temporal_sha == string(value("temporal_sha256")) || error("时序 H5 与参数表 SHA-256 不一致")
            sequence = get_snapshot_sequence(temporal_h5, static_h5)
            n_snapshots = length(sequence.snapshots)
            n_snapshots == Int(value("snapshots")) == 50 || error("要求50张 snapshots")
            all(s -> sum(s.degree) == 2*Int(value("edges_per_snapshot")), sequence.snapshots) ||
                error("快照的边数与参数表不一致")
            union_a = falses(spec.N, spec.N)
            for snapshot in sequence.snapshots
                union_a .|= snapshot.adjacency
            end
            connected(union_a) || error("时序 learning 的边并集必须连通")
            center = round(estimated_bcr; digits=1)
            for ratio in (center-distance):gap:(center+distance)
                ratio >= 0 || error("b/c 网格出现负值")
                push!(temporal_tasks, (; networkType, family=spec.family, N=spec.N, k=spec.k,
                    learning_mode=:temporal, p=Float64(p), g=Int(g), b=Float64(ratio*cost),
                    estimated_bcr, static_h5, temporal_h5, static_sha=spec.static_sha,
                    temporal_sha, n_snapshots, core_sha, driver_sha, outputFolder))
            end
        end
        if runStatic
            # The static baseline has one unchanged snapshot with L = I.
            center = round(spec.estimated_bcr; digits=1)
            for ratio in (center-distance):gap:(center+distance)
                ratio >= 0 || error("静态 b/c 网格出现负值")
                push!(static_tasks, (; networkType, family=spec.family, N=spec.N, k=spec.k,
                    learning_mode=:static, p=1.0, g=1, b=Float64(ratio*cost),
                    estimated_bcr=spec.estimated_bcr, static_h5, temporal_h5=static_h5,
                    static_sha=spec.static_sha, temporal_sha=spec.static_sha, n_snapshots=1,
                    core_sha, driver_sha, outputFolder))
            end
        end
    end
    tasks = vcat(temporal_tasks, static_tasks)
    isempty(tasks) && error("未选择任何任务")
    return tasks
end

function calculateFPCorD(task, direction, numRepetition, numGeneration,
                        selectionIntensity, cost, batch, progress)
    networkStructure = get_static_network(task.static_h5)
    temporal_networkStructure = task.learning_mode === :static ?
        SnapshotSequence([networkStructure]) : get_snapshot_sequence(task.temporal_h5, task.static_h5)
    config = RunConfig(update_rule=:DB, payoff_mode=:average, fitness_mode=:linear,
        num_repetitions=numRepetition, max_updates=numGeneration,
        selection_intensity=selectionIntensity, cost=cost, progress_interval=progress)
    validate_linear_fitness(config, networkStructure, task.b)
    label = "$(task.networkType) $(task.learning_mode) p=$(task.p) g=$(task.g) b=$(task.b) rho$direction"
    signature = bytes2hex(sha256(join((task.static_sha, task.temporal_sha,
        task.networkType, task.learning_mode, task.p, task.b, task.g, direction, numRepetition, numGeneration, selectionIntensity,
        cost, batch, task.core_sha, task.driver_sha, string(VERSION)), '|')))
    path = joinpath(task.outputFolder, "batch_$batch", "checkpoints",
        "$(task.networkType)_$(task.learning_mode)_p=$(task.p)_g=$(task.g)_b=$(task.b)_rho$(direction).jld2")
    if isfile(path)
        saved = load(path, "record")
        saved.signature == signature || error(
            "已有结果的模型/参数/输入发生变化，请改 resultFolder 后再运行：$path")
        println("已有结果，直接读取：$label")
        return saved
    end
    start = time()
    answer = calculate_fixation_probability(config, networkStructure,
        temporal_networkStructure, task.b, direction, task.g, label)
    record = (; signature, task.networkType, task.learning_mode, task.family, task.N, task.k,
        task.p, task.g, task.b, direction,
        numRepetition, batch, answer,
        elapsed_seconds=time()-start, static_sha=task.static_sha,
        temporal_sha=task.temporal_sha, core_sha=task.core_sha,
        driver_sha=task.driver_sha, julia_version=string(VERSION))
    atomic_save(path, record)
    return record
end

function pool_fixation_results(records)
    answers = [r.answer for r in records]
    return FixationResult(sum(a.trials for a in answers), sum(a.fixation for a in answers),
        sum(a.extinction for a in answers), sum(a.unresolved for a in answers),
        sum(a.total_fixation_updates for a in answers))
end

function write_results(outputFolder, tasks, results, selectionIntensity, cost)
    mkpath(outputFolder)
    paired = Any[]
    raw = Any[]
    for (task, batches) in zip(tasks, results)
        C = pool_fixation_results(first.(batches))
        D = pool_fixation_results(last.(batches))
        complete = C.unresolved == 0 && D.unresolved == 0
        # 有未吸收 trial 时保留计数，固定概率标为 NaN，不把它当成灭绝。
        fxC = complete ? fixation_probability(C) : NaN
        fxD = complete ? fixation_probability(D) : NaN
        difference = fxC - fxD
        stderr = complete ? sqrt(fxC*(1-fxC)/C.trials + fxD*(1-fxD)/D.trials) : NaN
        push!(paired, [task.networkType, task.p, task.g, task.b/cost, fxC, fxD,
            difference, stderr, task.estimated_bcr, C.trials, C.fixation, C.extinction,
            C.unresolved, D.trials, D.fixation, D.extinction, D.unresolved,
            mean_fixation_updates(C), mean_fixation_updates(D), complete,
            selectionIntensity, cost, sum(r.elapsed_seconds for r in Iterators.flatten(batches)),
            task.learning_mode, task.family, task.N, task.k, task.n_snapshots])
        for record in Iterators.flatten(batches)
            answer = record.answer
            push!(raw, [task.networkType, task.p, task.g, task.b, record.direction,
                answer.trials, answer.fixation, answer.extinction, answer.unresolved,
                answer.total_fixation_updates, record.batch, record.elapsed_seconds,
                record.static_sha, record.temporal_sha, record.core_sha, record.signature,
                task.learning_mode, task.family, task.N, task.k])
        end
        complete || @warn "存在未吸收 trial，需要增大 numGenerationInput 并使用新结果目录" task
    end
    header = ["network","p","g","b_over_c","fxC","fxD","fxC_minus_fxD",
        "difference_stderr","estimated_bcr","C_trials","C_fixation","C_extinction",
        "C_unresolved","D_trials","D_fixation","D_extinction","D_unresolved",
        "mean_C_fixation_updates","mean_D_fixation_updates","complete",
        "selection_intensity","cost","elapsed_seconds","learning_mode","family","N","k","n_snapshots"]
    rawheader = ["network","p","g","b","direction","trials","fixation","extinction",
        "unresolved","total_fixation_updates","batch","elapsed_seconds",
        "static_sha256","temporal_sha256","core_sha256","run_signature","learning_mode","family","N","k"]
    write_table(joinpath(outputFolder, "fixation_probabilities.tsv"), header, paired)
    write_table(joinpath(outputFolder, "raw_counts.tsv"), rawheader, raw)
    for mode in (:temporal, :static)
        rows = [r for r in paired if r[24] === mode]
        write_table(joinpath(outputFolder, "$(mode)_results.tsv"), header, rows)
    end
    write_bcr_summary(outputFolder, tasks, paired, cost)
    return paired
end

function write_table(path, columns, rows; delimiter='\t')
    mkpath(dirname(path))
    temporary = path * ".tmp"
    open(temporary, "w") do io
        writedlm(io, permutedims(columns), delimiter)
        for row in rows
            writedlm(io, permutedims(row), delimiter)
        end
    end
    mv(temporary, path; force=true)
end

# Fit rhoC - rhoD against b/c and use the zero crossing as the simulated threshold.
function linear_fit(x, y)
    xm, ym = mean(x), mean(y)
    sxx = sum(abs2, x .- xm)
    slope = sum((x .- xm).*(y .- ym))/sxx
    intercept = ym - slope*xm
    root = slope == 0 ? NaN : -intercept/slope
    residual = y .- (slope.*x .+ intercept)
    sse = sum(abs2, residual); sst = sum(abs2, y .- ym)
    r2 = sst == 0 ? NaN : 1 - sse/sst
    sigma2 = sse/(length(x)-2)
    root_se = slope == 0 ? NaN : sqrt(max(0.0,
        sigma2/slope^2*(1/length(x)+(root-xm)^2/sxx)))
    return (; root, slope, intercept, r2, root_se)
end

function write_bcr_summary(outputFolder, tasks, paired, cost)
    groups = unique([(t.networkType, t.p, t.g, t.learning_mode) for t in tasks])
    rows = Any[]
    for key in groups
        indices = findall(t -> (t.networkType, t.p, t.g, t.learning_mode) == key, tasks)
        task = tasks[first(indices)]
        x = [tasks[i].b/cost for i in indices]
        y = [paired[i][7] for i in indices]
        valid = all(isfinite, y)
        enough = length(x) >= 3 && length(unique(x)) >= 3
        fit = valid && enough ? linear_fit(x, y) :
            (root=NaN, slope=NaN, intercept=NaN, r2=NaN, root_se=NaN)
        bracketed = valid && minimum(y) <= 0 <= maximum(y)
        inside = isfinite(fit.root) && minimum(x) <= fit.root <= maximum(x)
        status = !valid ? "unresolved_trials_no_fit" : !enough ? "insufficient_points" :
            !isfinite(fit.root) ? "undefined_root" : fit.slope <= 0 ? "nonpositive_slope" :
            !inside ? "extrapolated_root" : !bracketed ? "no_sampled_sign_change" : "ok"
        push!(rows, [task.networkType, task.p, task.g, task.estimated_bcr, fit.root,
            fit.root-task.estimated_bcr, fit.slope, fit.intercept, fit.r2, fit.root_se,
            minimum(x), maximum(x), length(x), bracketed, inside, paired[first(indices)][10],
            task.learning_mode, task.family, task.N, task.k, status])
    end
    header = ["network","p","g","expected_bcr","bcr_linear","bcr_shift","slope","intercept",
        "R_squared","bcr_OLS_delta_SE","b_min","b_max","n_points","sampled_sign_change",
        "within_b_grid","numrep_per_direction","learning_mode","family","N","k","status"]
    for (suffix, delimiter) in [("tsv", '\t'), ("csv", ',')]
        write_table(joinpath(outputFolder, "bcr_summary.$suffix"), header, rows; delimiter)
        write_table(joinpath(outputFolder, "static_bcr_summary.$suffix"), header,
            [r for r in rows if r[17] === :static]; delimiter)
    end
end

function write_parameter_plan(outputFolder, tasks, numRepetition, numGeneration, intensity, cost)
    rows = [[t.networkType,t.family,t.N,t.k,t.learning_mode,t.p,t.g,t.b/cost,
        t.estimated_bcr,t.n_snapshots,numRepetition,numRepetition,numGeneration,intensity,cost,
        "DB","average","linear",t.static_h5,t.temporal_h5,t.static_sha,t.temporal_sha] for t in tasks]
    header = ["network","family","N","k","learning_mode","p","g","b_over_c",
        "expected_bcr","n_snapshots","numrep_C","numrep_D","max_updates","delta","cost",
        "update_rule","payoff_mode","fitness_mode","static_file","temporal_file",
        "static_sha256","temporal_sha256"]
    write_table(joinpath(outputFolder, "parameter_plan.tsv"), header, rows)
end

function mainProgramCalculateFpCandD(;
        networkTypes=network_list, probabilities=p_list, intervals=g_list,
        numRepetition=numRepetitionInput, numGeneration=numGenerationInput,
        selectionIntensity=selectionIntensityInput, cost=TTvalue,
        distance=SSDistance, gap=SSGap, workersWanted=numWorkers,
        outputFolder=resultFolder, progress=progressInterval,
        thetaValue=theta, synchronousValue=synchronous, runStatic=runStaticInput,
        prepareOnly=false)
    thetaValue == 0 || error("此程序对应 DB：theta 必须为0。")
    synchronousValue == false || error("此程序 payoff 必须来自固定 interaction。")
    numRepetition > 0 && numGeneration > 0 || error("trial 与更新上限必须为正整数")
    isfinite(cost) && cost > 0 && isfinite(selectionIntensity) && selectionIntensity >= 0 ||
        error("cost>0，selectionIntensity>=0，且必须有限")
    isfinite(distance) && distance >= 0 && isfinite(gap) && gap > 0 || error("distance>=0，gap>0")
    workersWanted >= 0 && progress >= 0 || error("worker数和进度间隔不能为负")
    trials_per_batch, remainder = divrem(numRepetition, NUM_BATCHES)
    remainder == 0 || error("The total trial count must divide evenly across the $NUM_BATCHES batches")
    println("[$(now())] Checking fixed networks, snapshot order and theoretical thresholds.")
    flush(stdout)
    tasks = prepare_tasks(networkTypes, probabilities, intervals, distance, gap, cost,
        outputFolder; runStatic)
    config = RunConfig(update_rule=:DB, payoff_mode=:average, fitness_mode=:linear,
        num_repetitions=trials_per_batch, max_updates=numGeneration,
        selection_intensity=selectionIntensity, cost=cost, progress_interval=progress)
    for task in tasks
        validate_linear_fitness(config, get_static_network(task.static_h5), task.b)
    end
    mkpath(outputFolder)
    lock_path = joinpath(outputFolder, ".run_lock")
    mkdir(lock_path)
    created = Int[]
    started = time()
    completed_tasks, results = NamedTuple[], Any[]
    try
        write_parameter_plan(outputFolder, tasks, numRepetition, numGeneration, selectionIntensity, cost)
        println("$(length(tasks)) b/c points. Each point has $numRepetition trials per invasion direction.")
        println("Progress is reported every $progress completed trials within each batch.")
        println("Output: $outputFolder")
        flush(stdout)
        prepareOnly && return tasks

        existing = nprocs() == 1 ? 0 : nworkers()
        wanted = min(workersWanted, length(tasks))
        if wanted > existing
            append!(created, addprocs(wanted-existing;
                exeflags=Cmd(["--startup-file=no", "--threads=1"]),
                env=["OPENBLAS_NUM_THREADS"=>"1", "OMP_NUM_THREADS"=>"1"]))
        end
        if nprocs() > 1
            driverpath = @__FILE__
            @sync for worker in workers()
                @async remotecall_wait(Base.include, worker, Main, driverpath)
            end
        end
        println("[$(now())] worker 已就绪：$(nprocs()-1) 个。")
        flush(stdout)
        do_one = task -> map(1:NUM_BATCHES) do batch
            C = calculateFPCorD(task, :C, trials_per_batch, numGeneration,
                selectionIntensity, cost, batch, progress)
            D = calculateFPCorD(task, :D, trials_per_batch, numGeneration,
                selectionIntensity, cost, batch, progress)
            (C, D)
        end
        for mode in (:temporal, :static)
            phase_tasks = [t for t in tasks if t.learning_mode === mode]
            isempty(phase_tasks) && continue
            println("[$(now())] 开始 $(mode)：$(length(phase_tasks)) 个 b/c 点。")
            flush(stdout)
            phase_results = nprocs() > 1 ? pmap(do_one, phase_tasks; batch_size=1) : map(do_one, phase_tasks)
            append!(completed_tasks, phase_tasks)
            append!(results, phase_results)
            write_results(outputFolder, completed_tasks, results, selectionIntensity, cost)
            println("[$(now())] $mode 完成，已保存计数及线性拟合结果。")
            flush(stdout)
        end
        paired = write_results(outputFolder, completed_tasks, results, selectionIntensity, cost)
        @printf("完成，共 %.2f 秒。结果目录：%s\n", time()-started, outputFolder)
        return paired
    finally
        isempty(created) || rmprocs(created)
        rm(lock_path)
    end
end

function main(args)
    if "--help" in args
        println("julia --project=. fig2/code/julia/synthetic_temporal_information.jl [--prepare-only|--smoke] [--workers=N] [--output=relative_directory]")
    else
        smoke = "--smoke" in args
        workersWanted = smoke ? 2 : numWorkers
        outputFolder = smoke ? joinpath(FIGURE_DIR, "results", "synthetic_smoke") : resultFolder
        for arg in args
            arg in ("--prepare-only", "--smoke") && continue
            if startswith(arg, "--workers=")
                workersWanted = parse(Int, split(arg, '='; limit=2)[2])
            elseif startswith(arg, "--output=")
                dir = replace(split(arg, '='; limit=2)[2], '\\' => '/')
                (isempty(dir) || startswith(dir, '/') || occursin(':', dir) ||
                    ".." in split(dir, '/')) && error("--output must be a relative directory within fig2")
                outputFolder = joinpath(FIGURE_DIR, dir)
            else
                error("Unknown argument: $arg")
            end
        end
        mainProgramCalculateFpCandD(; prepareOnly="--prepare-only" in args, workersWanted, outputFolder,
            numRepetition=smoke ? 40 : numRepetitionInput, distance=smoke ? 0.0 : SSDistance,
            progress=smoke ? 0 : progressInterval)
    end
end

if myid() == 1 && get(ENV, "TEMPORAL_INFORMATION_NO_AUTORUN", "0") != "1"
    main(ARGS)
end
