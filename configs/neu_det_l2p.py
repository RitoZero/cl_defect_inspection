# configs/neu_det_l2p.py
# Config cho NEU-DET dataset với L2P

def get_args_parser(subparsers):

    # ╔══════════════════════════════════════════════════╗
    # ║           CHỈNH SỬA Ở ĐÂY ĐỂ TUNE                ║
    # ╚══════════════════════════════════════════════════╝

    subparsers.add_argument('--size',    default=30,   type=int,   help='★ Số prompt trong pool — nên là bội số num_tasks')
    subparsers.add_argument('--top_k',   default=2,    type=int,   help='★ Chọn K prompt gần nhất cho mỗi ảnh (< size)')
    subparsers.add_argument('--length',  default=5,    type=int,   help='★ Số token mỗi prompt (5-20)')
    subparsers.add_argument('--pull_constraint_coeff', default=0.5, type=float, help='★ Trọng số key matching loss (0.1-1.0)')
    subparsers.add_argument('--epochs',  default=10,   type=int,   help='★ Số epoch train cho mỗi task')
    subparsers.add_argument('--lr',      default=0.06, type=float, help='★ Learning rate') #lr thực tế = lr_nhập × batch/256.
    subparsers.add_argument('--batch-size', default=32, type=int,  help='★ Batch size (giảm nếu OOM)')

    # ==================== MODEL (ViT) ====================
    subparsers.add_argument('--model',       default='vit_base_patch16_224', type=str, help='Tên ViT model trong timm') 
    subparsers.add_argument('--input-size',  default=224,   type=int)
    subparsers.add_argument('--pretrained',  default=True,               help='Dùng ImageNet pretrained weights')
    subparsers.add_argument('--drop',        default=0.0,   type=float)
    subparsers.add_argument('--drop-path',   default=0.0,   type=float)
    subparsers.add_argument('--global_pool', default='token', type=str)
    subparsers.add_argument('--head_type',   default='prompt', type=str)
    subparsers.add_argument('--freeze',      default=['blocks', 'patch_embed', 'cls_token', 'norm', 'pos_embed'], nargs='*', type=list)

    # ==================== PROMPT POOL (phần còn lại) ====================
    subparsers.add_argument('--prompt_pool',        default=True,      type=bool)
    subparsers.add_argument('--prompt_key',         default=True,      type=bool)
    subparsers.add_argument('--prompt_key_init',    default='uniform', type=str)
    subparsers.add_argument('--initializer',        default='uniform', type=str)
    subparsers.add_argument('--batchwise_prompt',   default=True,      type=bool)
    subparsers.add_argument('--embedding_key',      default='cls',     type=str,   help='cls hoặc mean làm query')
    subparsers.add_argument('--predefined_key',     default='',        type=str)
    subparsers.add_argument('--use_prompt_mask',    default=False,     type=bool)
    subparsers.add_argument('--shared_prompt_pool', default=False,     type=bool)
    subparsers.add_argument('--shared_prompt_key',  default=False,     type=bool)
    subparsers.add_argument('--pull_constraint',    default=True,                  help='Bật key matching loss')

    # ==================== OPTIMIZER ====================
    subparsers.add_argument('--opt',              default='adam',  type=str)
    subparsers.add_argument('--weight-decay',     default=0.0,     type=float)
    subparsers.add_argument('--clip-grad',        default=1.0,     type=float)
    subparsers.add_argument('--momentum',         default=0.9,     type=float)
    subparsers.add_argument('--opt-eps',          default=1e-8,    type=float)
    subparsers.add_argument('--opt-betas',        default=(0.9, 0.999), type=float, nargs='+')
    subparsers.add_argument('--reinit_optimizer', default=True,    type=bool,  help='Reset optimizer mỗi task')
    subparsers.add_argument('--unscale_lr',       default=True,    type=bool)

    # ==================== LR SCHEDULE ====================
    subparsers.add_argument('--sched',           default='constant', type=str)
    subparsers.add_argument('--warmup-lr',       default=1e-6,    type=float)
    subparsers.add_argument('--min-lr',          default=1e-5,    type=float)
    subparsers.add_argument('--warmup-epochs',   default=5,       type=int)
    subparsers.add_argument('--cooldown-epochs', default=10,      type=int)
    subparsers.add_argument('--decay-epochs',    default=30,      type=float)
    subparsers.add_argument('--decay-rate',      default=0.1,     type=float)
    subparsers.add_argument('--patience-epochs', default=10,      type=int)
    subparsers.add_argument('--lr-noise',        default=None,    type=float, nargs='+')
    subparsers.add_argument('--lr-noise-pct',    default=0.67,    type=float)
    subparsers.add_argument('--lr-noise-std',    default=1.0,     type=float)

    # ==================== CONTINUAL LEARNING ====================
    subparsers.add_argument('--num_tasks',   default=3,    type=int,  help='Số task CIL')
    subparsers.add_argument('--nb_classes',  default=6,    type=int,  help='Tổng số class NEU-DET')
    subparsers.add_argument('--train_mask',  default=True, type=bool, help='Mask class task khác khi train')
    subparsers.add_argument('--task_inc',    default=False,type=bool, help='Task-incremental learning')

    # ==================== AUGMENTATION ====================
    subparsers.add_argument('--smoothing',           default=0.1,      type=float)
    subparsers.add_argument('--train-interpolation', default='bicubic',type=str)
    subparsers.add_argument('--color-jitter',        default=None,     type=float)
    subparsers.add_argument('--aa',                  default=None,     type=str)
    subparsers.add_argument('--reprob',              default=0.0,      type=float)
    subparsers.add_argument('--remode',              default='pixel',  type=str)
    subparsers.add_argument('--recount',             default=1,        type=int)

    # ==================== DATA / OUTPUT ====================
    subparsers.add_argument('--data-path',   default='./data/NEU-DET', type=str)
    subparsers.add_argument('--dataset',     default='NEU-DET',        type=str)
    subparsers.add_argument('--shuffle',     default=False)
    subparsers.add_argument('--output_dir',  default='./output',       type=str)
    subparsers.add_argument('--eval',        action='store_true',      help='Chỉ eval, không train')
    subparsers.add_argument('--device',      default='cuda',           type=str)
    subparsers.add_argument('--seed',        default=42,               type=int)
    subparsers.add_argument('--num_workers', default=4,                type=int)

    # ==================== DISTRIBUTED ====================
    subparsers.add_argument('--world_size',  default=1,        type=int)
    subparsers.add_argument('--dist_url',    default='env://', type=str)

    # ==================== LOGGING ====================
    subparsers.add_argument('--print_freq',  default=0,   type=int, help='0 = tắt log từng batch')
    subparsers.add_argument('--pin-mem',     action='store_true')
    subparsers.add_argument('--no-pin-mem',  action='store_false', dest='pin_mem')
    subparsers.set_defaults(pin_mem=True)