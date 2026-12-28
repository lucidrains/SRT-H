set shell := ["bash", "-euo", "pipefail", "-c"]

python := if path_exists(".venv/bin/python") == "true" { ".venv/bin/python" } else { "python3" }
pytest := if path_exists(".venv/bin/pytest") == "true" { ".venv/bin/pytest" } else { "pytest" }
nim_dir := "SRT_H/envs/nim"
nim_cache := nim_dir / "__pycache__"

env_tests := "tests/test_cholecystectomy_env.py tests/test_fluid_hemostasis.py tests/test_appendectomy_env.py tests/test_inguinal_hernia_env.py tests/test_ventral_hernia_env.py tests/test_hernia_nedo_cloth.py tests/test_suturing_env.py tests/test_visuomotor_renderer.py tests/test_dvrk_arms.py tests/test_optics_and_staining.py tests/test_anatomical_variants.py tests/test_sim2real_upgrades.py"
core_tests := "tests/test_model.py tests/test_dagger.py"

# list available recipes
default:
    @just --list

# typecheck all nim physics modules
check-nim:
    for mod in math3d fem contact cloth dvrk optics cavity fascia fluid render appearance physiology chole_core append_core hernia_core ventral_core suture_core; do \
        nim check --hints:off "{{nim_dir}}/${mod}.nim"; \
    done

# remove cached nim shared libraries and hashes
clean-nim:
    rm -f "{{nim_cache}}"/*.so "{{nim_cache}}"/*.pyd "{{nim_cache}}"/*.hash

# clean and rebuild all nim simulator extensions
build-nim: clean-nim
    {{python}} -c "import nimporter_plus; from SRT_H.envs.nim import chole_core, append_core, hernia_core, ventral_core, suture_core"

# run cholecystectomy physics & policy tests
test-chole *args:
    {{pytest}} tests/test_cholecystectomy_env.py -v {{args}}

# run appendectomy physics & policy tests
test-append *args:
    {{pytest}} tests/test_appendectomy_env.py -v {{args}}

# run inguinal hernia (TAPP indirect/direct) physics & policy tests
test-hernia *args:
    {{pytest}} tests/test_inguinal_hernia_env.py -v {{args}}

# run ventral hernia (IPOM-Plus) physics & policy tests
test-ventral *args:
    {{pytest}} tests/test_ventral_hernia_env.py -v {{args}}

# run suturing physics & policy tests
test-suture *args:
    {{pytest}} tests/test_suturing_env.py -v {{args}}

# run all nim surgical simulator test suites
test-envs *args:
    {{pytest}} {{env_tests}} -v {{args}}

# run model and dagger test suites
test-core *args:
    {{pytest}} {{core_tests}} -v {{args}}

# run all tracked test suites
test *args:
    {{pytest}} {{env_tests}} {{core_tests}} -v {{args}}

# check nim, rebuild extensions from scratch, and run simulator tests
rebuild-test *args: check-nim build-nim
    {{pytest}} {{env_tests}} -v {{args}}
