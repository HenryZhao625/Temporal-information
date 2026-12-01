using Distributed, Printf, Dates, SHA, Statistics, LinearAlgebra
include(joinpath(@__DIR__, "simulation_core.jl"))
using .EmpiricalCore

################################################################################
# USER PARAMETERS: run this file directly, or see README.md for CLI controls.
################################################################################
const DATASETS = [:office, :student, :village] # select datasets; this is also their run order
const WINDOWS = Dict(:office => [2,6,8,24], :student => [4,6,10,24], :village => [24,48,72,96]) # Delta t in hours
const G_VALUES = Dict(:office => [10000], :student => [10000], :village => [10000])
const B_STEPS = Dict(:office => 0.25, :student => 0.25, :village => 0.10) # b/c spacing; also used for static L=I
const B_HALF_STEPS = 3               # points on EACH side; total = 2*B_HALF_STEPS+1
const INPUT_PARAMETERS_FILE = "inputparameters.tsv" # estimated b/c centers and network metadata
const RUN_STATIC = true             # run selected datasets' L=I baselines AFTER all temporal jobs
const NUMREP = 100_000_000            # per b/c point and invasion direction
const PROGRESS_INTERVAL = 5_000_000   # print after this many completed trials
const MAX_UPDATES = 100_000_000       # attempted updates per invasion trial
const DELTA = 0.01
const COST = 1.0                     # b is also b/c because c = 1
const UPDATE_RULE = :DB
const PAYOFF_MODE = :average         # avg_payoff on the STATIC interaction graph
const FITNESS_MODE = :linear         # fitness = 1 + delta * payoff
const DEFAULT_WORKERS = max(Sys.CPU_THREADS, 1) # use every available logical CPU
const FIGURE_DIR = normpath(joinpath(@__DIR__, "..", ".."))
const INPUT_DIR = joinpath(FIGURE_DIR, "data", "empirical")
const MODEL_VERSION = "fig2-empirical-temporal-information"

Base.@kwdef struct ExperimentOptions
    numrep::Int = NUMREP
    progress_interval::Int = PROGRESS_INTERVAL
    max_updates::Int = MAX_UPDATES
    delta::Float64 = DELTA
    cost::Float64 = COST
    workers::Int = DEFAULT_WORKERS
    mode::Symbol = :production
    prepare_only::Bool = false
    merge_only::Bool = false
    run_static::Bool = RUN_STATIC
    output::String = "results/empirical"
end

struct Condition
    dataset::Symbol
    delta_t_h::Int
    g::Int
    center::Float64
    step::Float64
end

# Static baselines have no snapshot window; dt=0 and g=1 are table identifiers.
# With a single unchanged L=I snapshot the dynamics is independent of g.
learning_mode(c::Condition) = c.delta_t_h == 0 ? :static : :temporal

struct ParameterPoint
    id::Int
    condition::Condition
    offset::Int
    b::Float64
    static_h5::String
    temporal_h5::String
    n_nodes::Int
    n_snapshots::Int
end

struct DirectionJob
    point::ParameterPoint
    direction::Symbol
    trials::Int
    signature::String
    path::String
end

# Like the user's reference: one worker owns a b point, computes all C trials,
# then all D trials. Reporting intervals never become scheduling units.
struct SimulationJob
    point::ParameterPoint
    C::DirectionJob
    D::DirectionJob
end

direction_jobs(jobs) = (job for pair in jobs for job in (pair.C,pair.D))

sha_file(path) = open(io -> bytes2hex(SHA.sha256(io)), path, "r")

function atomic_write(writer::Function, path::String)
    mkpath(dirname(path))
    tmp = path * ".tmp.$(getpid())"
    open(tmp, "w") do io
        writer(io)
        flush(io)
    end
    mv(tmp, path; force=true)
    return path
end

function write_table(path::String, header, rows; delimiter='\t')
    escape_cell(value) = begin
        s = string(value)
        occursin(string(delimiter), s) || occursin('"', s) || occursin('\n', s) ?
            "\"" * replace(s, "\"" => "\"\"") * "\"" : s
    end
    atomic_write(path) do io
        println(io, join(escape_cell.(header), delimiter))
        for row in rows
            length(row) == length(header) || error("Output schema mismatch: $path")
            println(io, join(escape_cell.(row), delimiter))
        end
    end
end

function validate_datasets(datasets)
    !isempty(datasets) && all(d -> d in (:office,:student,:village),datasets) ||
        error("DATASETS must select office, student and/or village")
    length(unique(datasets)) == length(datasets) || error("Duplicate values in DATASETS")
end

function dataset_b_step(dataset,b_steps)
    haskey(b_steps,dataset) || error("Missing B_STEPS[$dataset]")
    step = b_steps[dataset]
    step isa Real && isfinite(step) && step > 0 || error("B_STEPS[$dataset] must be positive and finite")
    return Float64(step)
end

function read_input_parameters()
    path = joinpath(INPUT_DIR,INPUT_PARAMETERS_FILE)
    lines = readlines(path)
    header = ["dataset","delta_t_h","g","estimated_bcr","N","n_snapshots","interaction_sha256","learning_sha256"]
    !isempty(lines) && split(first(lines), '\t') == header || error("Unexpected input parameter table schema: $path")
    parameters = Dict{Tuple{Symbol,Int,Int},NamedTuple}()
    for line in lines[2:end]
        isempty(strip(line)) && continue
        f = split(line, '\t')
        length(f) == length(header) || error("Invalid input parameter row: $line")
        dataset, dt, g = Symbol(f[1]), parse(Int,f[2]), parse(Int,f[3])
        key = (dataset,dt,g)
        haskey(parameters,key) && error("Duplicate input parameters for $key")
        n_nodes, n_snapshots = parse(Int,f[5]), parse(Int,f[6])
        dt >= 0 && g > 0 && n_nodes > 0 && n_snapshots > 0 || error("Invalid network parameters for $key")
        if dt == 0
            g == 1 && n_snapshots == 1 && f[7] == f[8] ||
                error("Static baseline must describe one unchanged snapshot (dt=0, g=1)")
        end
        parameters[key] = (estimated_bcr=parse(Float64,f[4]), n_nodes=n_nodes, n_snapshots=n_snapshots,
            interaction_sha256=String(f[7]), learning_sha256=String(f[8]))
    end
    return parameters
end

function load_conditions(parameters;run_static=RUN_STATIC,datasets=DATASETS,windows=WINDOWS,g_values=G_VALUES,b_steps=B_STEPS)
    validate_datasets(datasets)
    B_HALF_STEPS isa Integer && B_HALF_STEPS >= 1 || error("B_HALF_STEPS must be an integer >= 1")
    for dataset in datasets
        dataset_b_step(dataset,b_steps)
        haskey(windows,dataset) && haskey(g_values,dataset) || error("Missing WINDOWS or G_VALUES for $dataset")
        for (name,values) in (("WINDOWS",windows[dataset]),("G_VALUES",g_values[dataset]))
            !isempty(values) && all(v -> v isa Integer && v > 0,values) ||
                error("$name[$dataset] must contain positive integers")
            length(unique(values)) == length(values) || error("Duplicate values in $name[$dataset]")
        end
    end
    expected = [(d,t,g) for d in datasets for t in sort(collect(windows[d])) for g in sort(collect(g_values[d]))]
    run_static && append!(expected, ((d,0,1) for d in datasets))
    missing = filter(key -> !haskey(parameters,key),expected)
    isempty(missing) || error("Missing conditions in $INPUT_PARAMETERS_FILE: " *
        join(["$(k[1]) dt=$(k[2])h g=$(k[3])" for k in missing],", "))
    conditions = Condition[]
    for key in expected
        center = parameters[key].estimated_bcr
        step = dataset_b_step(key[1],b_steps)
        isfinite(center) && center - B_HALF_STEPS*step > 0 || error("Invalid estimated b/c or grid range for $key")
        push!(conditions,Condition(key...,center,step))
    end
    return conditions
end

function network_files(dataset,dt)
    interaction = "base_networks/$(dataset).h5"
    return interaction, dt == 0 ? interaction : "snapshots/$(dataset)_$(dt)h.h5"
end

function learning_sequence(p::ParameterPoint)
    learning_mode(p.condition) === :static && return SnapshotSequence([get_static_network(p.static_h5)])
    return get_snapshot_sequence(p.temporal_h5,p.static_h5)
end

function verify_input_hashes(parameters)
    manifest = Dict{String,String}()
    for ((dataset,dt,_), row) in parameters
        for (relative, digest) in zip(network_files(dataset,dt), (row.interaction_sha256,row.learning_sha256))
            get!(manifest,relative,digest) == digest || error("Inconsistent input SHA256: $relative")
        end
    end
    for (relative,digest) in manifest
        full = joinpath(INPUT_DIR,relative)
        isfile(full) || error("Missing packaged input: $relative")
        sha_file(full) == digest || error("Packaged input SHA256 mismatch: $relative")
    end
    return sort!(collect(manifest);by=first)
end

function is_connected(adjacency)
    visited = falses(size(adjacency,1)); visited[1] = true
    queue = [1]
    while !isempty(queue)
        i = pop!(queue)
        for j in axes(adjacency,2)
            if adjacency[i,j] && !visited[j]
                visited[j] = true
                push!(queue,j)
            end
        end
    end
    return all(visited)
end

function prepare_points(conditions, parameters, validation_path; cost=COST)
    isfinite(cost) && cost > 0 || error("Grid cost must be positive and finite")
    metadata = Dict{Tuple{Symbol,Int},NamedTuple}()
    validation = Any[]
    for (dataset,dt) in unique([(c.dataset,c.delta_t_h) for c in conditions])
        interaction, learning = network_files(dataset,dt)
        static_h5, temporal_h5 = joinpath(INPUT_DIR,interaction), joinpath(INPUT_DIR,learning)
        static = get_static_network(static_h5)
        sequence = dt == 0 ? SnapshotSequence([static]) : get_snapshot_sequence(temporal_h5,static_h5)
        n = length(static.degree)
        n == Dict(:office=>92,:student=>180,:village=>84)[dataset] || error("Node count mismatch")
        is_connected(static.adjacency) || error("Static network disconnected: $dataset")
        union_a = falses(n,n)
        for snapshot in sequence.snapshots
            union_a .|= snapshot.adjacency
        end
        union_a == static.adjacency || error("Temporal edge union differs from static graph: $dataset $dt")
        T = length(sequence.snapshots)
        metadata[(dataset,dt)] = (;static_h5,temporal_h5,n,T)
        push!(validation,[dataset,dt,n,sum(static.degree)÷2,T,true,true,
            join([count(==(0),s.degree) for s in sequence.snapshots],";"),
            sha_file(static_h5),sha_file(temporal_h5),dt == 0 ? :static : :temporal])
    end
    write_table(validation_path,["dataset","delta_t_h","n_nodes","static_edges","n_snapshots",
        "static_connected","union_matches_static","isolates_per_snapshot","static_sha256","temporal_sha256","learning_mode"],validation)
    points = ParameterPoint[]
    for c in conditions
        m = metadata[(c.dataset,c.delta_t_h)]
        expected = parameters[(c.dataset,c.delta_t_h,c.g)]
        (m.n,m.T) == (expected.n_nodes,expected.n_snapshots) || error("Network dimension mismatch for $(c.dataset) dt=$(c.delta_t_h)h")
        for offset in -B_HALF_STEPS:B_HALF_STEPS
            push!(points,ParameterPoint(length(points)+1,c,offset,cost*(c.center+offset*c.step),
                m.static_h5,m.temporal_h5,m.n,m.T))
        end
    end
    return points
end

function run_config(o::ExperimentOptions, trials::Int=o.numrep)
    RunConfig(update_rule=UPDATE_RULE,payoff_mode=PAYOFF_MODE,fitness_mode=FITNESS_MODE,
        num_repetitions=trials,max_updates=o.max_updates,selection_intensity=o.delta,
        cost=o.cost,progress_interval=o.progress_interval)
end

function descriptor(o::ExperimentOptions, manifest;datasets=DATASETS,windows=WINDOWS,g_values=G_VALUES,b_steps=B_STEPS)
    entries = [MODEL_VERSION,"julia=$(VERSION)","rng=Random.default_rng()","order=original_first_snapshot_cyclic",
        "numrep=$(o.numrep)","scheduling=b_point_C_then_D_full_trials","max_updates=$(o.max_updates)",
        "delta=$(o.delta)","cost=$(o.cost)",
        "update=$(UPDATE_RULE)","payoff=$(PAYOFF_MODE)","fitness=$(FITNESS_MODE)",
        "core_sha256=$(sha_file(joinpath(@__DIR__,"simulation_core.jl")))",
        "driver_sha256=$(sha_file(@__FILE__))",
        "datasets=$(join(datasets,','))","grid_half_steps=$(B_HALF_STEPS)","centers=estimated_bcr",
        "input_parameters_sha256=$(sha_file(joinpath(INPUT_DIR,INPUT_PARAMETERS_FILE)))",
        "run_static=$(o.run_static)","phase_order=all_temporal_then_static_L_equals_I"]
    for dataset in datasets
        append!(entries,["$(dataset)_windows=$(join(windows[dataset],','))",
            "$(dataset)_g_values=$(join(g_values[dataset],','))","$(dataset)_b_step=$(dataset_b_step(dataset,b_steps))"])
    end
    append!(entries, ["$relative=$digest" for (relative,digest) in manifest])
    return join(entries,'\n')
end

function build_jobs(points,o::ExperimentOptions,signature,output_root)
    jobs = SimulationJob[]
    # All temporal points precede static points; each phase is in dataset/dt/g/b order.
    for p in points
        directions = DirectionJob[]
        for direction in (:C,:D)
            path = joinpath(output_root,"checkpoints",@sprintf("point_%03d",p.id),"$(direction).tsv")
            push!(directions,DirectionJob(p,direction,o.numrep,signature,path))
        end
        push!(jobs,SimulationJob(p,directions[1],directions[2]))
    end
    return jobs
end

const CHECKPOINT_HEADER = join(["run_signature","point_id","direction","trials",
    "fixation","extinction","unresolved","total_fixation_updates","elapsed_seconds","row_sha256"],'\t')

function read_checkpoint(job::DirectionJob)
    isfile(job.path) || return nothing
    lines = readlines(job.path)
    length(lines)==2 && lines[1]==CHECKPOINT_HEADER || error("Malformed checkpoint: $(job.path)")
    f = split(lines[2],'\t')
    length(f)==10 || error("Incomplete checkpoint: $(job.path)")
    bytes2hex(SHA.sha256(join(f[1:end-1],'\t'))) == f[end] || error("Checkpoint checksum mismatch: $(job.path)")
    expected = string.([job.signature,job.point.id,job.direction,job.trials])
    f[1:4] == expected || error("Checkpoint parameters mismatch: $(job.path)")
    fix,ext,unresolved,updates = parse.(Int64,f[5:8])
    min(fix,ext,unresolved,updates)>=0 && fix+ext+unresolved==job.trials || error("Invalid checkpoint counts")
    updates >= fix || error("Invalid fixation time sum")
    return FixationResult(job.trials,fix,ext,unresolved,updates)
end

function job_complete(job::SimulationJob)
    c,d = read_checkpoint(job.C),read_checkpoint(job.D)
    return c !== nothing && d !== nothing
end

function run_direction(job::DirectionJob,o::ExperimentOptions)
    read_checkpoint(job) === nothing || return (status=:skipped,path=job.path)
    p = job.point
    static = get_static_network(p.static_h5)
    sequence = learning_sequence(p)
    config = run_config(o,job.trials)
    validate_linear_fitness(config,static,p.b)
    started = time()
    label = learning_mode(p.condition) === :static ?
        @sprintf("%s static L=I b=%.8f %s",p.condition.dataset,p.b,job.direction) :
        @sprintf("%s dt=%dh g=%d b=%.8f %s",p.condition.dataset,
        p.condition.delta_t_h,p.condition.g,p.b,job.direction)
    println("[worker $(myid()) | $label] START $(job.trials) trials")
    flush(stdout)
    result = calculate_fixation_probability(config,static,sequence,p.b,job.direction,
        p.condition.g,label)
    fields = [job.signature,p.id,job.direction,result.trials,
        result.fixation,result.extinction,result.unresolved,result.total_fixation_updates,time()-started]
    body = join(string.(fields),'\t')
    atomic_write(job.path) do io
        println(io,CHECKPOINT_HEADER)
        println(io,body,'\t',bytes2hex(SHA.sha256(body)))
    end
    @printf("[worker %d | %s] DONE %d trials (%.1fs)\n",myid(),label,job.trials,time()-started)
    flush(stdout)
    return (status=:complete,path=job.path)
end

function run_pair_job_safely(pair::SimulationJob,o::ExperimentOptions)
    for job in (pair.C,pair.D)
        try
            run_direction(job,o)
        catch err
            err isa InterruptException && rethrow()
            path = job.path * ".error.txt"
            bt = catch_backtrace()
            atomic_write(path) do io
                println(io,Dates.now())
                showerror(io,err,bt)
            end
            return (status=:error,path=path)
        end
    end
    return (status=:complete,path=pair.D.path)
end

function run_job_phases(jobs,o::ExperimentOptions,active)
    for mode in (:temporal,:static)
        phase_jobs = [j for j in jobs if learning_mode(j.point.condition) === mode]
        isempty(phase_jobs) && continue
        pending = [j for j in phase_jobs if !job_complete(j)]
        println("Phase $mode: $(length(phase_jobs)) b-point jobs; remaining=$(length(pending))")
        flush(stdout)
        if !isempty(pending)
            statuses = isempty(active) ? map(j -> run_pair_job_safely(j,o),pending) :
                pmap(j -> run_pair_job_safely(j,o),WorkerPool(active),pending;batch_size=1)
            failures = filter(s -> s.status === :error,statuses)
            isempty(failures) || error("$(length(failures)) failed $mode b-point jobs. See error files, fix and rerun to resume: $(first(failures).path)")
        end
        # A separate blocking map/pmap for each phase is the scheduling barrier.
        all(job_complete,phase_jobs) || error("Incomplete $mode phase; the next phase cannot start")
        println("Phase $mode complete: both directions saved for every b point")
        flush(stdout)
    end
end

function linear_fit(x,y)
    length(x)==length(y) && length(x)>=3 || error("At least three matching fit points needed")
    xm,ym = mean(x),mean(y)
    sxx = sum(abs2,x .- xm)
    sxx>0 || error("Distinct b values required")
    slope = sum((x .- xm).*(y .- ym))/sxx
    intercept = ym-slope*xm
    root = slope==0 ? NaN : -intercept/slope
    residual = y .- (slope.*x .+ intercept)
    sse = sum(abs2,residual); sst = sum(abs2,y .- ym)
    r2 = sst==0 ? NaN : 1-sse/sst
    sigma2 = sse/(length(x)-2)
    # OLS residual-based delta-method SE of -intercept/slope.
    root_se = slope==0 ? NaN : sqrt(max(0.0,sigma2/slope^2*(1/length(x)+(root-xm)^2/sxx)))
    return (;root,slope,intercept,r2,root_se)
end

function merge_results(points,jobs,o::ExperimentOptions,output_root)
    totals = Dict{Tuple{Int,Symbol},FixationResult}()
    for job in direction_jobs(jobs)
        result = read_checkpoint(job)
        result === nothing && error("Cannot publish complete results: missing $(job.path)")
        key = (job.point.id,job.direction)
        haskey(totals,key) && error("Duplicate complete-direction result: $key")
        totals[key] = result
    end
    result_rows = Any[]
    fit_data = Dict{Tuple{Symbol,Int,Int},Vector{Tuple{Float64,Float64}}}()
    total_unresolved = 0
    for p in points
        c,d = totals[(p.id,:C)],totals[(p.id,:D)]
        c.trials==d.trials==o.numrep || error("Merged repetition count mismatch")
        total_unresolved += c.unresolved+d.unresolved
        pc_lower,pc_upper = c.fixation/c.trials,(c.fixation+c.unresolved)/c.trials
        pd_lower,pd_upper = d.fixation/d.trials,(d.fixation+d.unresolved)/d.trials
        pc = c.unresolved==0 ? pc_lower : NaN
        pd = d.unresolved==0 ? pd_lower : NaN
        difference = pc-pd
        se = sqrt(pc*(1-pc)/c.trials+pd*(1-pd)/d.trials)
        status = c.unresolved+d.unresolved==0 ? "complete" : "unresolved_trials"
        k = p.condition
        push!(result_rows,[k.dataset,k.delta_t_h,k.g,p.id,p.offset,p.b,o.cost,p.b/o.cost,
            k.center,k.step,pc,pd,difference,se,c.fixation,c.extinction,c.unresolved,
            d.fixation,d.extinction,d.unresolved,c.trials,d.trials,
            mean_fixation_updates(c),mean_fixation_updates(d),pc_lower,pc_upper,pd_lower,pd_upper,
            pc_lower-pd_upper,pc_upper-pd_lower,p.n_nodes,p.n_snapshots,
            o.delta,UPDATE_RULE,PAYOFF_MODE,FITNESS_MODE,o.max_updates,learning_mode(k),status])
        push!(get!(fit_data,(k.dataset,k.delta_t_h,k.g),Tuple{Float64,Float64}[]),(p.b/o.cost,difference))
    end
    header = ["dataset","delta_t_h","g","point_id","offset","b","cost","b_over_c","expected_bcr","b_step",
        "fxC","fxD","fxC_minus_fxD","difference_SE","fix_C","extinct_C","unresolved_C",
        "fix_D","extinct_D","unresolved_D","trials_C","trials_D","mean_fixation_updates_C","mean_fixation_updates_D",
        "fxC_lower","fxC_upper","fxD_lower","fxD_upper","difference_lower","difference_upper","N","n_snapshots",
        "delta","update_rule","payoff_mode","fitness_mode","max_updates","learning_mode","status"]
    # CSV is directly readable by MATLAB, Excel, Python and R.
    write_table(joinpath(output_root,"all_results.csv"),header,result_rows;delimiter=',')
    write_table(joinpath(output_root,"all_results.tsv"),header,result_rows)
    bcr_rows = Any[]
    for condition in unique([p.condition for p in points])
        k = (condition.dataset,condition.delta_t_h,condition.g)
        xy = sort(fit_data[k];by=first)
        x,y = first.(xy),last.(xy)
        length(x)==2*B_HALF_STEPS+1 || error("Incomplete configured BCR grid group")
        valid = all(isfinite,y)
        fit = valid ? linear_fit(x,y) : (root=NaN,slope=NaN,intercept=NaN,r2=NaN,root_se=NaN)
        bracketed = valid && minimum(y)<=0<=maximum(y)
        inside = isfinite(fit.root) && minimum(x)<=fit.root<=maximum(x)
        status = !valid ? "unresolved_trials_no_fit" : fit.slope<=0 ? "nonpositive_slope" :
            !inside ? "extrapolated_root" : !bracketed ? "no_sampled_sign_change" : "ok"
        push!(bcr_rows,[k...,condition.center,fit.root,fit.root-condition.center,fit.slope,fit.intercept,
            fit.r2,fit.root_se,minimum(x),maximum(x),length(x),bracketed,inside,o.numrep,learning_mode(condition),status])
    end
    bcr_header = ["dataset","delta_t_h","g","expected_bcr","bcr_linear","bcr_shift","slope","intercept",
        "R_squared","bcr_OLS_delta_SE","b_min","b_max","n_points","sampled_sign_change","within_b_grid",
        "numrep_per_direction","learning_mode","status"]
    write_table(joinpath(output_root,"bcr_summary.csv"),bcr_header,bcr_rows;delimiter=',')
    write_table(joinpath(output_root,"bcr_summary.tsv"),bcr_header,bcr_rows)
    static_rows = [r for r in result_rows if r[end-1] === :static]
    static_bcr_rows = [r for r in bcr_rows if r[end-1] === :static]
    if !isempty(static_rows)
        write_table(joinpath(output_root,"static_results.csv"),header,static_rows;delimiter=',')
        write_table(joinpath(output_root,"static_results.tsv"),header,static_rows)
        write_table(joinpath(output_root,"static_bcr_summary.csv"),bcr_header,static_bcr_rows;delimiter=',')
        write_table(joinpath(output_root,"static_bcr_summary.tsv"),bcr_header,static_bcr_rows)
    end
    atomic_write(joinpath(output_root,"completion.txt")) do io
        println(io,"completed_at=$(Dates.now())")
        println(io,"mode=$(o.mode)")
        println(io,"parameter_points=$(length(points))")
        println(io,"temporal_points=$(count(p -> learning_mode(p.condition) === :temporal,points))")
        println(io,"static_points=$(length(static_rows))")
        println(io,"trials_per_point_per_direction=$(o.numrep)")
        println(io,"total_trials=$(2*length(points)*o.numrep)")
        println(io,"unresolved_trials=$total_unresolved")
        println(io,"bcr_groups_requiring_review=$(count(r -> r[end] != "ok",bcr_rows))")
    end
    return (;result_rows,bcr_rows,total_unresolved)
end

function write_plan(points,o,path)
    header = ["dataset","delta_t_h","g","point_id","offset","b","b_over_c","expected_bcr","b_step",
        "numrep_C","numrep_D","N","n_snapshots","delta","cost","update_rule","payoff_mode","fitness_mode","learning_mode"]
    rows = [[p.condition.dataset,p.condition.delta_t_h,p.condition.g,p.id,p.offset,p.b,p.b/o.cost,
        p.condition.center,p.condition.step,o.numrep,o.numrep,p.n_nodes,p.n_snapshots,
        o.delta,o.cost,UPDATE_RULE,PAYOFF_MODE,FITNESS_MODE,learning_mode(p.condition)] for p in points]
    write_table(path,header,rows)
end

function validate_options(o)
    o.numrep>0 && o.max_updates>0 || error("numrep and max_updates must be positive")
    o.progress_interval>=0 || error("progress_interval must be nonnegative (0 disables progress)")
    o.workers>=0 || error("workers must be nonnegative")
    isfinite(o.delta) && o.delta>=0 && isfinite(o.cost) && o.cost>0 || error("Invalid delta/cost")
    (isabspath(o.output) || occursin(':',o.output)) && error("--output must be a directory relative to this package")
    any(==(".."),split(replace(o.output,'\\'=>'/'),'/')) && error("Output must stay in the package")
end

function run_experiment(o::ExperimentOptions=ExperimentOptions();datasets=DATASETS,windows=WINDOWS,g_values=G_VALUES,b_steps=B_STEPS)
    validate_options(o)
    parameters = read_input_parameters()
    manifest = verify_input_hashes(parameters)
    conditions = load_conditions(parameters;run_static=o.run_static,datasets,windows,g_values,b_steps)
    desc = descriptor(o,manifest;datasets,windows,g_values,b_steps)
    signature = bytes2hex(SHA.sha256(desc))
    output_root = joinpath(FIGURE_DIR,o.output,"$(o.mode)_"*signature[1:16])
    mkpath(output_root)
    lock_path = joinpath(output_root,".run_lock")
    isdir(lock_path) && error("Run is locked: $lock_path. If its process has stopped, remove this lock directory before resuming.")
    mkdir(lock_path)
    added = Int[]
    try
        write(joinpath(lock_path,"owner.txt"),"pid=$(getpid())\nstarted=$(Dates.now())\n")
        points = prepare_points(conditions,parameters,joinpath(output_root,"network_validation.tsv");cost=o.cost)
        write_plan(points,o,joinpath(output_root,"parameter_plan.tsv"))
        for p in points
            validate_linear_fitness(run_config(o),get_static_network(p.static_h5),p.b)
        end
        jobs = build_jobs(points,o,signature,output_root)
        atomic_write(joinpath(output_root,"run_configuration.txt")) do io
            println(io,desc)
            println(io,"run_signature=$signature")
            println(io,"mode=$(o.mode)")
            println(io,"requested_workers=$(o.workers)")
            println(io,"parameter_points=$(length(points))")
            println(io,"bcr_groups=$(length(conditions))")
            println(io,"temporal_groups=$(count(c -> learning_mode(c) === :temporal,conditions))")
            println(io,"static_groups=$(count(c -> learning_mode(c) === :static,conditions))")
            println(io,"b_point_jobs=$(length(jobs))")
            println(io,"direction_runs=$(2*length(jobs))")
            println(io,"progress_interval=$(o.progress_interval)")
        end
        println("Figure 2B empirical simulations: $(length(conditions)) groups, $(length(points)) b/c points")
        println("DB, average payoff, linear fitness, delta=$(o.delta), c=$(o.cost)")
        println("Original snapshot order; start at snapshot 1; g counts attempted single-node updates")
        o.run_static && println("All temporal jobs finish before selected datasets' static baselines; static learning is one unchanged L=I snapshot")
        println("numrep=$(o.numrep) per direction; total trials=$(2*length(points)*o.numrep); b-point jobs=$(length(jobs))")
        println("Each worker runs all C trials then all D trials for one b point; progress every $(o.progress_interval) completed trials")
        println("Output: $output_root")
        if o.prepare_only
            println("Input and grid validation complete. No simulation was started.")
            return (;output_root,points,jobs)
        end
        pending = [job for job in jobs if !job_complete(job)]
        println("Completed b-point jobs=$(length(jobs)-length(pending)); remaining=$(length(pending))")
        o.merge_only && !isempty(pending) && error("Merge needs both directions for all b points; $(length(pending)) incomplete")
        if !isempty(pending)
            if nprocs()==1 && o.workers>0
                worker_count = min(o.workers,length(pending))
                append!(added,addprocs(worker_count;exeflags=Cmd(["--startup-file=no","--threads=1"]),env=["OPENBLAS_NUM_THREADS"=>"1","OMP_NUM_THREADS"=>"1"]))
            end
            active = nprocs()==1 ? Int[] : workers()
            source = @__FILE__
            @sync for worker in active
                @async begin
                    if !remotecall_fetch(isdefined,worker,Main,:SimulationJob)
                        remotecall_wait(Base.include,worker,Main,source)
                    end
                end
            end
            println("Active worker processes=$(length(active)); one Julia/BLAS thread per worker")
            flush(stdout)
            run_job_phases(jobs,o,active)
        end
        merged = merge_results(points,jobs,o,output_root)
        println("Unified outputs: all_results.csv / all_results.tsv and bcr_summary.csv / bcr_summary.tsv")
        o.run_static && println("Static outputs: static_results.csv / static_results.tsv and static_bcr_summary.csv / static_bcr_summary.tsv")
        println("Unresolved trials=$(merged.total_unresolved). Completed: $(Dates.now())")
        return (;output_root,points,jobs,merged)
    finally
        isempty(added) || rmprocs(added)
        rm(lock_path;recursive=true,force=true)
    end
end

function parse_options(args)
    smoke = "--smoke" in args
    values = Dict{String,String}()
    allowed = Set(["workers","numrep","progress-interval","max-updates","output"])
    flags = Set(["--smoke","--prepare-only","--merge-only"])
    for arg in args
        arg in flags && continue
        startswith(arg,"--") && occursin('=',arg) || error("Unknown argument: $arg")
        k,v = split(arg[3:end],'=';limit=2)
        k in allowed || error("Unknown option: $k")
        haskey(values,k) && error("Duplicate option: $k")
        values[k]=v
    end
    intopt(k,default) = parse(Int,get(values,k,string(default)))
    return ExperimentOptions(numrep=intopt("numrep",smoke ? 100 : NUMREP),
        progress_interval=intopt("progress-interval",smoke ? 25 : PROGRESS_INTERVAL),
        max_updates=intopt("max-updates",MAX_UPDATES),
        workers=intopt("workers",smoke ? 2 : DEFAULT_WORKERS),
        mode=smoke ? :smoke : :production,prepare_only="--prepare-only" in args,
        merge_only="--merge-only" in args,output=get(values,"output","results/empirical"))
end

if myid()==1 && get(ENV,"TEMPORAL_INFORMATION_NO_AUTORUN","0")!="1"
    if "--help" in ARGS
        println("julia --project=. fig2/code/julia/empirical_temporal_information.jl [--prepare-only|--smoke|--merge-only] [--workers=N] [--numrep=N] [--progress-interval=N] [--max-updates=N] [--output=relative_directory]")
    else
        validate_datasets(DATASETS)
        options = parse_options(ARGS)
        for group in ((:office, :student), (:village,))
            datasets = filter(d -> d in group, DATASETS)
            isempty(datasets) || run_experiment(options; datasets)
        end
    end
end
