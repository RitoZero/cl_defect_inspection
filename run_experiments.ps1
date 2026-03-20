# run_experiments.ps1
# Chạy: .\run_experiments.ps1

$configs = @(
    @{size=30; topk=2; coeff=0.5; epochs=10; lr=0.03},
    @{size=40; topk=2; coeff=0.5; epochs=10; lr=0.03},
    @{size=50; topk=2; coeff=0.5; epochs=10; lr=0.03},
    @{size=30; topk=2; coeff=0.4; epochs=10; lr=0.03},
    @{size=30; topk=2; coeff=0.3; epochs=10; lr=0.03},
    @{size=30; topk=2; coeff=0.2; epochs=10; lr=0.03},
    @{size=30; topk=2; coeff=0.1; epochs=10; lr=0.03},
    @{size=30; topk=2; coeff=0.7; epochs=10; lr=0.05},
    @{size=30; topk=2; coeff=0.8; epochs=10; lr=0.05},
    @{size=30; topk=2; coeff=0.9; epochs=10; lr=0.05},
    @{size=30; topk=2; coeff=0.5; epochs=10; lr=0.02},
    @{size=30; topk=2; coeff=0.5; epochs=10; lr=0.01},
    @{size=30; topk=2; coeff=0.5; epochs=10; lr=0.04},
    @{size=30; topk=2; coeff=0.5; epochs=10; lr=0.05},
    @{size=30; topk=2; coeff=0.5; epochs=10; lr=0.06},
    @{size=30; topk=2; coeff=0.5; epochs=10; lr=0.07},
    @{size=30; topk=2; coeff=0.5; epochs=10; lr=0.08},
    @{size=30; topk=2; coeff=0.5; epochs=10; lr=0.09},
    @{size=30; topk=2; coeff=0.5; epochs=10; lr=0.005}
)

foreach ($c in $configs) {
    Write-Host "Running: size=$($c.size) top_k=$($c.topk) coeff=$($c.coeff)" -ForegroundColor Cyan
    python main.py neu_det_l2p `
        --data-path "./data/NEU-DET" `
        --size $c.size `
        --top_k $c.topk `
        --pull_constraint_coeff $c.coeff `
        --epochs $c.epochs `
        --lr $c.lr
}

Write-Host "All experiments done!" -ForegroundColor Green