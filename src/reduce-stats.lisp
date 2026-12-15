;;;; reduce-stats.lisp — 归约、统计、排序、nan 感知统计、信号类函数

(in-package :clvt)

(defun vt-unravel-index (offset shape strides)
  "将物理偏移还原为逻辑坐标列表。"
  (loop with rem = offset
        for dim in shape
        for stride in strides
        collect (multiple-value-bind (idx r)
                    (floor rem stride)
                  (setf rem r) idx)))

(defun %bool-clamp! (v)
  "把 `:bool` 张量的**逻辑元素**就地收敛到 {0,1}（非零 → 1），返回 V。

   存在的理由：`%BOOL-FLAG` 只在「元素经过一次显式转换」时才起作用。归约
   内核里有一整条路径（`%SMALL-INT-AXIS-FORM` 生成的 `%KERNEL-ROW-ACC` /
   `%KERNEL-SINGLE-AXIS` 实例）是**直接把累加器写进结果缓冲区**的：

       (setf (aref od out-ptr) acc)          ; od 声明为 (unsigned-byte 8)

   于是一个列的布尔计数 2 被原样写进布尔数组 —— `(vt-sum b :axis 0)`
   的 dtype 说结果是 `:bool`，`vt-to-list` 却给出 `(2 1 1 2)`。这不是
   「值不对」，是**布尔数组里出现了越界字节**，破的是 §17.1 那条 0/1
   不变量；再往后任何 `(aref data i)` 的直接读取都会拿到 2。

   `vt-cast` 那条路（`%KERNEL-SMALL-GENERAL` 的写回）本来就是对的，本函数
   对它是幂等的，所以放在归约出口统一调用，不必判断走了哪条内核。

   只碰**逻辑元素**（按 shape/strides 走），共享缓冲里的其它位置不动 ——
   归约结果经常是 `:out` 传进来的视图。"
  (let ((d (vt-data v)))
    (when (typep d '(simple-array (unsigned-byte 8) (*)))
      (let ((shape (vt-shape v))
            (strides (vt-strides v))
            (off (vt-offset v)))
        (if (vt-contiguous-p v)
            ;; 连续：直接线性扫（offset 已经算进起止）
            (loop for i from off below (+ off (vt-size v))
                  do (when (> (aref d i) 1) (setf (aref d i) 1)))
            ;; 非连续 / 0 维 / 1 维：按 strides 走
            (labels ((walk (dims strs o)
                       (if (null dims)
                           (when (> (aref d o) 1) (setf (aref d o) 1))
                           (dotimes (i (car dims))
                             (walk (cdr dims) (cdr strs)
                                   (+ o (* i (car strs))))))))
              (walk shape strides off))))))
  v)

;;; ============================================================
;;; 编译期算子描述
;;; ============================================================

(eval-when (:compile-toplevel :load-toplevel :execute)

  (defparameter +all-lts+ (append +kernel-lts+ +small-int-lts+)
    "全部 8 种元素类型（= 8 种逻辑 dtype）。用于空归约单位元等
     需要覆盖全部逻辑 dtype 的编译期展开。")

  (defun %op-arg-p (op)
    "是否为 arg 类归约（输出索引）。"
    (member op '(:argmax :argmin :nanargmax :nanargmin)))

  (defun %reduce-dtype-error (op-name in-dtype out-dtype)
    "归约器遇到「内核没有这个 (输入 dtype × 结果 dtype) 实例」时抛的错。

     原来两处报的是 `unsupported output dtype (UNSIGNED-BYTE 8)` —— 那是
     **物理 Lisp 元素类型**，而用户手里写的是 `:dtype :bool`。两边对不上，
     报错等于没报：用户看到 `(UNSIGNED-BYTE 8)` 只会以为自己传错了 dtype。

     真正的原因有两类，分开说：
       · 结果要 :bool 但输入不是 :bool —— 布尔结果只能从布尔输入直接归约；
         整数/浮点的「非零判定」得先算出数值再 `vt-astype`（numpy 允许
         `np.sum(int_arr, dtype=bool)`，本库不做，见 §17.10.15 的偏差表）。
       · 其它组合 —— 内核只为 8 种逻辑 dtype 实例化，换一个就行。"
    (flet ((kn (d) (if (keywordp d) (format nil ":~(~a~)" d) (string-downcase (princ-to-string d)))))
      (error "~a: 不支持「~a 输入 → ~a 结果」这对 dtype。~a"
             (string-downcase (princ-to-string op-name)) (kn in-dtype) (kn out-dtype)
             (if (eq out-dtype :bool)
                 (if (eq in-dtype :bool)
                     "布尔归约的内核没有实例化到这个组合，请报告。"
                     ":bool 结果只接受 :bool 输入；需要布尔结果请先按数值归约，再 (vt-astype 结果 :bool)。")
                 "内核只覆盖 8 种逻辑 dtype，请换一个 :dtype 或先用 vt-astype 转换输入。"))))

  (defun %op-base (op)
    (ecase op
      ((:max :nanmax :argmax :nanargmax) :max)
      ((:min :nanmin :argmin :nanargmin) :min)
      ((:sum :nansum) :sum)
      ((:prod :nanprod) :prod)
      ((:all) :all)
      ((:any) :any)))

  (defun %op-nan-skip-p (op)
    (member op '(:nanmax :nanmin :nansum :nanprod :nanargmax :nanargmin)))

  (defun %op-nan-prop-p (op)
    (member op '(:max :min :argmax :argmin)))

  (defun %dtype->lt (dtype)
    (case dtype
      (:float64 'double-float)
      (:float32 'single-float)
      (:int64   '(signed-byte 64))
      (:int32   '(signed-byte 32))
      (:int16   '(signed-byte 16))
      (:int8    '(signed-byte 8))
      (:uint8   '(unsigned-byte 8))
      (:uint16  '(unsigned-byte 16))
      ;; :bool 与 :uint8 共用物理存储（§17.1）；归约内核只按元素类型特化，
      ;; 因此布尔输入天然复用 (unsigned-byte 8) 的那套内核。
      (:bool    '(unsigned-byte 8))
      (t nil)))

  (defun %et->lt (in-et)
    (cond ((equal in-et 'double-float)     'double-float)
          ((equal in-et 'single-float)     'single-float)
          ((equal in-et '(signed-byte 64)) '(signed-byte 64))
          ((equal in-et '(signed-byte 32)) '(signed-byte 32))
          ((equal in-et '(signed-byte 16)) '(signed-byte 16))
          ((equal in-et '(signed-byte 8))  '(signed-byte 8))
          ((equal in-et '(unsigned-byte 8))  '(unsigned-byte 8))
          ((equal in-et '(unsigned-byte 16)) '(unsigned-byte 16))
          (t nil)))

  (defun %lt-rank (lt)
    (cond ((eq lt 'double-float) 5)
          ((eq lt 'single-float) 4)
          ((equal lt '(signed-byte 64)) 3)
          ((equal lt '(signed-byte 32)) 2)
          ((equal lt '(signed-byte 16)) 1)
          ((equal lt '(unsigned-byte 16)) 1)
          ((equal lt '(signed-byte 8)) 0)
          ((equal lt '(unsigned-byte 8)) 0)
          (t -1)))

  (defun %small-int-lt-p (lt)
    (member lt '((signed-byte 16) (signed-byte 8)
                 (unsigned-byte 8) (unsigned-byte 16))))

  (defun %op-acc-lt (op lt res-lt)
    "累加器 Lisp 类型：sum/prod 提升到 lt/res-lt 中较宽者（小整型按
     numpy 语义提升到 int64 累加，避免中途回绕）；
     max/min/arg 用 lt；all/any 用 int64。"
    (cond
      ((member (%op-base op) '(:all :any)) '(signed-byte 64))
      ((%op-arg-p op) lt)
      ((and (member (%op-base op) '(:sum :prod))
            (or (equal lt '(signed-byte 32))
                (%small-int-lt-p lt)))
       '(signed-byte 64))
      (t (if (>= (%lt-rank lt) (%lt-rank res-lt)) lt res-lt))))

  (defun %small-int-extreme (dtype which)
    "小整型 dtype 的可表示极值（which=:min 取最小值，:max 取最大值）。
     运行时辅助，供 %kernel-small-general 的 max/min 初始化使用。
     `:bool` 的极值是 0 / 1：布尔归约的 max 单位元为 0（False）、
     min 单位元为 1（True），与 numpy 的 `np.max(bool_array)` 一致。"
    (ecase dtype
      (:int8   (if (eq which :min) -128  127))
      (:int16  (if (eq which :min) -32768 32767))
      (:uint8  (if (eq which :min) 0     255))
      (:uint16 (if (eq which :min) 0     65535))
      (:bool   (if (eq which :min) 0     1))))

  (defun %cast-form (lt form)
    (cond ((eq lt 'double-float) `(coerce ,form 'double-float))
          ((eq lt 'single-float) `(coerce ,form 'single-float))
          ((equal lt '(signed-byte 64)) `(%coerce-int64 ,form))
          ((equal lt '(signed-byte 32)) `(%coerce-int32 ,form))
          ((equal lt '(signed-byte 16)) `(%coerce-int16 ,form))
          ((equal lt '(signed-byte 8))  `(%coerce-int8 ,form))
          ((equal lt '(unsigned-byte 8))  `(%coerce-uint8 ,form))
          ((equal lt '(unsigned-byte 16)) `(%wrap-uint16 ,form))
          (t form)))

  (defun %op-init (op lt res-lt)
    "归约初始值（编译期常量，类型与 acc-lt 匹配）。"
    (let* ((acc-lt (%op-acc-lt op lt res-lt))
           (skip   (%op-nan-skip-p op)))
      (ecase (%op-base op)
        (:sum  (cond ((eq acc-lt 'double-float) 0.0d0)
                     ((eq acc-lt 'single-float) 0.0s0)
                     (t 0)))
        (:prod (cond ((eq acc-lt 'double-float) 1.0d0)
                     ((eq acc-lt 'single-float) 1.0s0)
                     (t 1)))
        (:all 1)
        (:any 0)
        (:max  (cond ((and skip (eq acc-lt 'double-float)) '(vt-get-nan :float64))
                     ((and skip (eq acc-lt 'single-float)) '(vt-get-nan :float32))
                     ((eq acc-lt 'double-float) '+vt-dfloat-neg-inf+)
                     ((eq acc-lt 'single-float) '+vt-sfloat-neg-inf+)
                     ((equal acc-lt '(signed-byte 64)) -9223372036854775808)
                     ((equal acc-lt '(signed-byte 32)) -2147483648)
                     ((equal acc-lt '(signed-byte 16)) -32768)
                     ((equal acc-lt '(signed-byte 8)) -128)
                     ((equal acc-lt '(unsigned-byte 8)) 0)
                     ((equal acc-lt '(unsigned-byte 16)) 0)
                     (t 0)))
        (:min  (cond ((and skip (eq acc-lt 'double-float)) '(vt-get-nan :float64))
                     ((and skip (eq acc-lt 'single-float)) '(vt-get-nan :float32))
                     ((eq acc-lt 'double-float) '+vt-dfloat-pos-inf+)
                     ((eq acc-lt 'single-float) '+vt-sfloat-pos-inf+)
                     ((equal acc-lt '(signed-byte 64)) 9223372036854775807)
                     ((equal acc-lt '(signed-byte 32)) 2147483647)
                     ((equal acc-lt '(signed-byte 16)) 32767)
                     ((equal acc-lt '(signed-byte 8)) 127)
                     ((equal acc-lt '(unsigned-byte 8)) 255)
                     ((equal acc-lt '(unsigned-byte 16)) 65535)
                     (t 0))))))
  
  (defun %op-out-dtype (op in-dtype)
    (case op
      ;; numpy 的逻辑归约返回 bool_（§17）：全归约给 0 维 :bool 张量，
      ;; 沿轴归约给 :bool 数组。此前承载为 :int8，导致 `vt-all` 的结果
      ;; 能被当成整数继续算术（True+True=2），语义立刻跑偏。
      ((:all :any) :bool)
      ;; numpy 的 argmax/argmin 返回 intp（64 位平台为 int64）；
      ;; 修正（审查 P2#1）：原实现返回 :int32，与 numpy 不符。
      ((:argmax :argmin :nanargmax :nanargmin) :int64)
      ((:sum :prod :nansum :nanprod)
       (case in-dtype
         ;; numpy：整数与布尔的 sum/prod 一律提升到 int64（bool 也是「整数类」，
         ;; `np.sum(np.array([True,True]))` 是 2，dtype int64）。
         ((:bool :int8 :uint8 :int16 :uint16 :int32) :int64)
         (t in-dtype)))
      (t in-dtype)))

  ) ; end eval-when

;;; ============================================================
;;; 归约步宏
;;; ============================================================

(defmacro %op-step (op acc val lt acc-lt)
  "生成一次 acc ← f(acc, val) 更新。val 类型 lt，acc 类型 acc-lt。"
  (let* ((base (%op-base op))
         (skip (%op-nan-skip-p op))
         (prop (%op-nan-prop-p op))
         (float (subtypep lt 'float))
         (casted (if (equal lt acc-lt) val (%cast-form acc-lt val))))
    (ecase base
      (:sum  (if (and skip float)
                 `(when (not (%nan-p ,val)) (incf ,acc ,casted))
                 `(incf ,acc ,casted)))
      (:prod (if (and skip float)
                 `(when (not (%nan-p ,val)) (setf ,acc (* ,acc ,casted)))
                 `(setf ,acc (* ,acc ,casted))))
      (:all  `(when (zerop ,val) (setf ,acc 0)))
      (:any  `(when (/= ,val 0) (setf ,acc 1)))
      (:max  (cond ((and skip float)
                    ;; 跳过 NaN（nanmax）：初值本身就是 NaN（全 NaN 时结果即 NaN），
                    ;; 所以「acc 是 NaN 且 val 不是」必须替换。与下面的传播写法
                    ;; 结构相同、NaN 判据互补 —— 快路径都只做一次比较，
                    ;; NaN 只在「没变大」时才去分辨，省掉原先每元素两次
                    ;; `%NAN-P` 无条件求值。
                    `(if (> ,val ,acc)
                         (setf ,acc ,casted)
                         (when (and (not (%nan-p ,val)) (%nan-p ,acc))
                           (setf ,acc ,casted))))
                   ((and prop float)
                    ;; 传播 NaN（amax）：acc 一旦成为 NaN，后续 `(> val acc)` 恒假，
                    ;; 自动保持；「首个 NaN 优先」靠慢分支里的 `(%nan-p acc)` 保证。
                    `(if (> ,val ,acc)
                         (setf ,acc ,casted)
                         (when (and (%nan-p ,val) (not (%nan-p ,acc)))
                           (setf ,acc ,casted))))
                   (t `(when (> ,val ,acc) (setf ,acc ,casted)))))
      (:min  (cond ((and skip float)
                    `(if (< ,val ,acc)
                         (setf ,acc ,casted)
                         (when (and (not (%nan-p ,val)) (%nan-p ,acc))
                           (setf ,acc ,casted))))
                   ((and prop float)
                    `(if (< ,val ,acc)
                         (setf ,acc ,casted)
                         (when (and (%nan-p ,val) (not (%nan-p ,acc)))
                           (setf ,acc ,casted))))
                   (t `(when (< ,val ,acc) (setf ,acc ,casted))))))))

(defmacro %op-arg-step (op acc best-i r val lt acc-lt)
  "生成一次 arg 更新：acc ← val，best-i ← r。acc-lt 对 arg 恒等于 lt。"
  (declare (ignore acc-lt))
  (let* ((base (%op-base op))
         (skip (%op-nan-skip-p op))
         (prop (%op-nan-prop-p op))
         (float (subtypep lt 'float)))
    (ecase base
      (:max (cond ((and skip float)
                   `(cond ((%nan-p ,val) nil)
                          ((%nan-p ,acc) (setf ,acc ,val ,best-i ,r))
                          ((> ,val ,acc) (setf ,acc ,val ,best-i ,r))))
                  ((and prop float)
                   `(cond ((%nan-p ,val)
                           (when (not (%nan-p ,acc))
                             (setf ,acc ,val ,best-i ,r)))
                          ((%nan-p ,acc) nil)
                          ((> ,val ,acc) (setf ,acc ,val ,best-i ,r))))
                  (t `(when (> ,val ,acc) (setf ,acc ,val ,best-i ,r)))))
      (:min (cond ((and skip float)
                   `(cond ((%nan-p ,val) nil)
                          ((%nan-p ,acc) (setf ,acc ,val ,best-i ,r))
                          ((< ,val ,acc) (setf ,acc ,val ,best-i ,r))))
                  ((and prop float)
                   `(cond ((%nan-p ,val)
                           (when (not (%nan-p ,acc))
                             (setf ,acc ,val ,best-i ,r)))
                          ((%nan-p ,acc) nil)
                          ((< ,val ,acc) (setf ,acc ,val ,best-i ,r))))
                  (t `(when (< ,val ,acc) (setf ,acc ,val ,best-i ,r))))))))

;;; ============================================================
;;; 三条内核路径宏
;;; ============================================================

(defmacro %kernel-global (op lt res-lt)
  "路径 1：连续 + 全局。"
  (let* ((acc-lt (%op-acc-lt op lt res-lt))
         (init   (%op-init   op lt res-lt))
         (arg-p  (%op-arg-p  op))
         (nan-skip-arg (and arg-p (%op-nan-skip-p op) (subtypep lt 'float))))
    `(locally (declare (optimize (speed 3) (safety 0)))
       (let ((d (the (simple-array ,lt (*)) in-data)))
         (let ((acc (the ,acc-lt ,init))
             ,@(when arg-p `((best-i 0)))
             (p   (the fixnum in-off))
             (end (the fixnum (+ in-off in-size))))
         (declare (type fixnum p end)
                  ,@(when arg-p '((type fixnum best-i))))
         (loop while (< p end) do
           (let ((v (the ,lt (aref d p))))
             ,(if arg-p
                  `(%op-arg-step ,op acc best-i (- p in-off) v ,lt ,acc-lt)
                  `(%op-step ,op acc v ,lt ,acc-lt)))
           (incf p))
         ,@(when nan-skip-arg
             `((when (%nan-p acc)
                 (error "~a: All-NaN slice encountered" ',op))))
           (setf (aref (the (simple-array ,res-lt (*)) res-data) res-off)
                 ,(%cast-form res-lt (if arg-p 'best-i 'acc))))))))

(defmacro %kernel-single-axis (op lt res-lt)
  "路径 2 的列扫内核：连续 + 归约区可塌成一层（单轴或多轴连续区间）。

   单路 + 指针递增：每轮一次 `(incf p inner)` 取代
   `(+ in-base (* r inner) i)` 的那次乘法与两次加法。
   性能的关键不在这里的写法，而在调用点外面那层
   `(locally (declare (optimize (speed 3) (safety 0))))` —— 见
   %CONTIG-AXIS-BODY 的说明；没有它每条 `aref` 都带边界比较。

   arg 族（argmax/argmin）与其余算子共用同一模板，只是内层调用
   %OP-ARG-STEP（额外维护 best-i 与线性下标）。"
  (let* ((acc-lt (%op-acc-lt op lt res-lt))
         (init   (%op-init   op lt res-lt))
         (arg-p  (%op-arg-p  op))
         (nan-skip-arg (and arg-p (%op-nan-skip-p op) (subtypep lt 'float))))
    (if arg-p
        ;; ---- arg 族：单路（保持原样）----
        `(let ((d  (the (simple-array ,lt (*)) in-data))
               (od (the (simple-array ,res-lt (*)) res-data))
               (init-v (the ,acc-lt ,init)))
           (declare (type fixnum outer red inner))
           (dotimes (o outer)
             (let ((in-base (the fixnum (+ in-off (* o red inner)))))
               (declare (type fixnum in-base))
               (dotimes (i inner)
                 (let ((acc init-v) (best-i 0))
                   (declare (type ,acc-lt acc) (type fixnum best-i))
                   (dotimes (r red)
                     (let ((v (the ,lt (aref d (the fixnum (+ in-base (* r inner) i))))))
                       (%op-arg-step ,op acc best-i r v ,lt ,acc-lt)))
                   ,@(when nan-skip-arg
                       `((when (%nan-p acc)
                           (error "~a: All-NaN slice encountered" ',op))))
                   (setf (aref od (the fixnum (+ res-off (* o inner) i)))
                         ,(%cast-form res-lt 'best-i)))))))
        ;; ---- 非 arg：单路 + 指针递增 ----
        ;;
        ;; 这里试过「四个输出行并行」，不划算：`%%REDUCE-<NAME>` 是把全部
        ;; dtype × 全部选路编在一起的巨型函数（`sum` 的反汇编近 5 万行），
        ;; 再塞进四套累加器与四个索引变量之后寄存器被挤爆 —— 反汇编里每个
        ;; `(incf c0 inner)` 都退化成「存栈再读回」，实测 safety 1 下
        ;; 2.05 ms、safety 0 下反而 3.9 ms，比单路还慢。
        ;; 单路 + 指针递增（每轮一次 `(incf p inner)`，替代
        ;; `(+ in-base (* r inner) i)` 的一次乘法 + 两次加法）才是净收益。
        `(let ((d  (the (simple-array ,lt (*)) in-data))
               (od (the (simple-array ,res-lt (*)) res-data))
               (init-v (the ,acc-lt ,init)))
           (declare (type fixnum outer red inner))
           (dotimes (o outer)
             (let ((in-base  (the fixnum (+ in-off (* o red inner))))
                   (out-base (the fixnum (+ res-off (* o inner)))))
               (declare (type fixnum in-base out-base))
               (dotimes (i inner)
                 (let ((acc init-v) (p (the fixnum (+ in-base i))))
                   (declare (type ,acc-lt acc) (type fixnum p))
                   (dotimes (r red)
                     (let ((v (the ,lt (aref d p))))
                       (%op-step ,op acc v ,lt ,acc-lt))
                     (incf p inner))
                   (setf (aref od (the fixnum (+ out-base i)))
                         ,(%cast-form res-lt 'acc))))))))))

(defconstant +row-acc-min-inner+ 16
  "行累加内核（%KERNEL-ROW-ACC）的启用门槛：内层维 ≥ 16 个元素。
   内层维太窄时「累加器常驻 L1」没有意义（累加器本身只有几十字节，
   而每行只有 1~2 条 cache line），反而多一次临时数组分配与写回，
   此时列扫内核（%KERNEL-SINGLE-AXIS）本来就是顺序访问。")

(eval-when (:compile-toplevel :load-toplevel :execute)

  (defun %small-int-axis-form (op)
    "窄整型（4 种逻辑级 dtype）的沿轴归约分派：in-lt × res-lt 全部实例化。

     与存储级 dtype 用同一套内核模板，只是 in-lt 换成窄整型：
     内层维够宽走行累加（%KERNEL-ROW-ACC），否则走列扫（%KERNEL-SINGLE-AXIS）。
     这两个内核的输入侧都只有 `(the (simple-array ,lt (*)))` 与
     `%op-step`，对窄整型成立（累加器提升到 int64 由 %OP-ACC-LT 决定）。

     单独成函数、而不是写进 DEF-VT-REDUCE 的模板里：模板已经是三层嵌套的
     反引号，再往里塞「按类型展开的 cond」既读不懂也容易括号错位。"
    `(cond
       ,@(loop for lt in '((signed-byte 16) (signed-byte 8)
                           (unsigned-byte 16) (unsigned-byte 8))
               collect
               `((equal in-et ',lt)
                 (cond
                   ;; res-lt 用 +ALL-LTS+：窄整型输入的 max/min 结果**保持**
                   ;; 输入 dtype（int8 进 int8 出），sum/prod 才提升到 int64。
                   ;; 只列 +KERNEL-LTS+ 会让 `(vt-amax int16-array)` 报
                   ;; "unsupported output dtype (SIGNED-BYTE 16)"。
                   ,@(loop for rlt in +all-lts+
                           collect
                           `((equal res-lt ',rlt)
                             (if (>= inner +row-acc-min-inner+)
                                 (%kernel-row-acc ,op ,lt ,rlt)
                                 (%kernel-single-axis ,op ,lt ,rlt))))
                   (t (%reduce-dtype-error (format nil "vt-~a" ',op) (vt-dtype tensor) final-out-dtype)))))
       (t (error "vt-~a: unsupported input dtype ~a" ',op in-et))))

  (defun %contig-axis-test ()
    "路径 2 的几何条件：输入/输出都连续，且归约轴在 shape 里连成一段。

     连成一段是「多层轴塌成一层」的充要条件：单轴天然满足；
     (0 1)、(1 2) 满足；(0 2) 不满足（中间夹着一层不归约的轴）。

     **全归约（AXES = NIL）也连成一段** —— 它归约的是 [0, rank) 这一段，
     OUTER = 1 / RED = size / INNER = 1。此前这里写 `(consp axes)` 把全归约
     排除在外，理由是「全归约走路径 1」；但路径 1 只服务 4 种存储级 dtype，
     于是 bool / int8 / uint8 / int16 / uint16 的**全归约**掉进路径 3 的
     里程计（`%kernel-small-general`），1M 元素实测 9.2 ms，而同一条数据
     沿轴归约只要 0.36 ms（差 25 倍）。放开之后窄整型全归约走
     `%kernel-single-axis`（RED = size、INNER = 1 时它就是一条扁平指针
     递增循环），与路径 3 的累加次序完全相同（r = 0,1,2,…），故**逐位不变**。

     存储级 dtype 不受影响：路径 1 的测试在前，条件严格更宽
     （`global` + 连续，不看 res 连续性与轴形态），连续全归约仍由它接走；
     非连续的存储级全归约在路径 2 这里仍然不满足 `(vt-contiguous-p tensor)`。"
    '((vt-contiguous-p tensor)
      (vt-contiguous-p res)
      (or (null axes)                     ; 全归约：归约 [0, rank) 这一段
          (loop for x in axes
                for y in (cdr axes)
                always (= y (1+ x))))))

  (defun %contig-axis-body (op arg-p kernel)
    "路径 2 的 clause body（**forms 列表**，供 CONS 拼到测试条件后面）。

     三种内容共用同一段几何量绑定（A/B/OUTER/RED/INNER），只在内层分叉：
       · arg 族：只有列扫实例（argmax/argmin 只接受单轴，无需门槛判断）；
       · 窄整型：行累加或列扫（由 %SMALL-INT-AXIS-FORM 决定）；
       · 存储级：内层维够宽走行累加，否则列扫。
     代码本体是一层反引号模板，读起来就是真代码；KERNEL 是
     (lambda (macro-name) form)，把 DEF-VT-REDUCE 里的局部 DISPATCH 包一层。"
    (let ((inner-form
            (cond (arg-p (funcall kernel '%kernel-single-axis))
                  (t `(if (member in-et +small-int-ets+ :test #'equal)
                          ,(%small-int-axis-form op)
                          (if (>= inner +row-acc-min-inner+)
                              ,(funcall kernel '%kernel-row-acc)
                              ,(funcall kernel '%kernel-single-axis)))))))
      `((let* ((a (the fixnum (if axes (first axes) 0)))
               (b (the fixnum (if axes
                                  (1+ (the fixnum (car (last axes))))
                                  (length in-shape))))
               (outer (let ((r 1))
                        (dotimes (i a r)
                          (setf r (* r (the fixnum (nth i in-shape)))))))
               (red (let ((r 1))
                      (loop for i from a below b
                            do (setf r (* r (the fixnum (nth i in-shape)))))
                      r))
               (inner (let ((r 1))
                        (loop for i from b below (length in-shape)
                              do (setf r (* r (the fixnum (nth i in-shape)))))
                        r)))
          (declare (fixnum a b outer red inner))
          ;; 内核执行区单独放开优化：`%%REDUCE-<NAME>` 整体保留默认 safety
          ;; （轴解析、dtype 校验、错误报告都在这一层，属 §7 的 API 层），
          ;; 但下面这段纯下标运算若按 safety 1 编译，每条 `(aref d i)` 都会
          ;; 生成一次边界比较 + 越界跳转、每次整数加法都跟一条 `JO`，
          ;; 反汇编里 4 路并行的四个累加器之间还夹着大量栈溢出/回填 ——
          ;; 实测 1M f64 沿最内轴 2.35 ms，手写同结构 0.45 ms，差额全在这里。
          (locally (declare (optimize (speed 3) (safety 0)))
            ,inner-form)))))

  (defun %contig-axis-clause (op arg-p dispatch)
    "生成「归约轴连成一段」的那条 COND clause（恒为 1 条，包成列表便于 ,@）。

     一条 clause 覆盖四种情形，几何条件只判一次：
       单轴 / 多轴  ×  存储级 dtype / 窄整型
     arg 族只服务单轴 + 存储级：numpy 的 argmax/argmin 不接受轴元组，
     窄整型也没有 arg 实例（留在路径 3 的 %KERNEL-SMALL-GENERAL）。

     结构与写法：测试条件由 %CONTIG-AXIS-TEST 拼、代码由 %CONTIG-AXIS-BODY
     用反引号写，这里只做 `(cons 测试 body)` 的装配 —— 不再用 '(quote ...)
     手搭整棵 clause（那样既读不懂，也最容易数错括号）。"
    (let* ((kernel (lambda (macro-name) (funcall dispatch macro-name)))
           (extra (if arg-p
                      '((= (length axes) 1)
                        (not (member in-et +small-int-ets+ :test #'equal)))
                      '((not (eq (vt-data res) in-data)))))
           (test (cons 'and (append (%contig-axis-test) extra))))
      (list (cons test (%contig-axis-body op arg-p kernel))))))


(defmacro %kernel-row-acc (op lt res-lt)
  "行累加内核：连续 + 归约区可塌成一层 + 内层维够宽（INNER ≥ %ROW-ACC-MIN-INNER）。

   列扫内核（%KERNEL-SINGLE-AXIS）的内层循环是「固定列 i，沿归约轴跨 stride 走」，
   步长 = INNER。
   axis=0 时 INNER = n（1000×1000 即 8KB）：每个 (r,i) 都要换一条 cache line，
   整列扫完再扫下一列时那些行早已被挤出 L2 —— 实测 sum@axis0 1M 需要 3ms，
   而同一份数据 numpy 只要 0.15ms。amax@axis0 更差（20ms）。

   本路径把内层维整体当成累加器：acc[0..INNER) 常驻 L1，按**行**顺序推进，
   一次读取正好是一条连续区间，两个流（d 与 acc）都是顺序的。

   铁律 1（连续性只影响选路）：同一输出元素看到的累加次序仍是
   r = 0,1,2,… 与列扫内核完全一致，故结果**逐位相同**；
   只是把「不同输出元素之间」的循环翻到外层，不改变任何单个元素的求和顺序。

   arg 族不进本路径（需要同步维护下标数组，收益/复杂度不划算）。"
  (let* ((acc-lt (%op-acc-lt op lt res-lt))
         (init   (%op-init   op lt res-lt)))
    `(let ((d  (the (simple-array ,lt (*)) in-data))
           (od (the (simple-array ,res-lt (*)) res-data))
           (init-v (the ,acc-lt ,init)))
       (declare (type fixnum outer red inner))
       (let ((acc (make-array inner :element-type ',acc-lt)))
         (declare (type (simple-array ,acc-lt (*)) acc))
         (dotimes (o outer)
           (let ((in-base (the fixnum (+ in-off (* o red inner))))
                 (out-base (the fixnum (+ res-off (* o inner)))))
             (declare (type fixnum in-base out-base))
             (dotimes (i inner) (setf (aref acc i) init-v))
             (dotimes (r red)
               (let ((row (the fixnum (+ in-base (* r inner)))))
                 (declare (type fixnum row))
                 (dotimes (i inner)
                   (%op-step ,op (aref acc i) (aref d (the fixnum (+ row i)))
                             ,lt ,acc-lt))))
             (dotimes (i inner)
               (setf (aref od (the fixnum (+ out-base i)))
                     ,(%cast-form res-lt '(aref acc i))))))))))

(defmacro %kernel-general (op lt res-lt)
  "路径 3：通用回退（支持非连续 :out）。

   单轴归约（n-red = 1）另有一条**指针递增**通路：把「每元素一次三重里程计
   （算 offset、算 linear、推 red-idx）」换成「读一次、指针 += 步长」。
   顺序完全不变（r 仍是 0,1,2,…，arg 族的 linear 仍是 r），故逐位相同。

   两条通路是**各自独立的整段循环**，不是循环体内的 `(if (= n-red 1) …)`：
   后者会让多轴那条（全归约走它）的寄存器分配变差 —— 实测 f64 全归约
   sum/prod 反而慢 11~23%，而单轴那条并没有因此更快。判定放在循环外，
   每条循环都保持原来的形态。

   实测 1000×1000 转置视图：`sum :axis 0` 4.44 → 0.58 ms、
   `sum :axis 1` 5.03 → 0.70、`amax :axis 0` 5.05 → 0.81、
   `argmax :axis 0` 5.13 → 1.08、`sum :axis 0`（步进 2）2.25 → 0.37。"
  (let* ((acc-lt (%op-acc-lt op lt res-lt))
         (init   (%op-init   op lt res-lt))
         (arg-p  (%op-arg-p  op))
         (nan-skip-arg (and arg-p (%op-nan-skip-p op) (subtypep lt 'float))))
    ;; 下面两个都是**生成期**函数（不是展开结果里的宏）：两条循环共用
    ;; 「取一个元素喂给算子」与「一个输出元素的完整处理」两段代码。
    ;; 写成 FLET 而不是 MACROLET，因为后者的内层反引号里的 `,lt` 会在
    ;; 展开期（而不是生成期）求值，`lt` 那时不存在。
    (flet ((step-form (off lin)
             `(let ((v (the ,lt (aref d (the fixnum ,off)))))
                ,(if arg-p
                     `(%op-arg-step ,op acc best-i ,lin v ,lt ,acc-lt)
                     `(%op-step ,op acc v ,lt ,acc-lt))))
           (body-form (traversal)
             ;; 一个输出元素的完整处理：算基址 → 遍历 TRAVERSAL → 写回 → 推进
             `(let ((base in-off))
                (declare (type fixnum base))
                (dotimes (dd n-non)
                  (incf base (* (aref non-idx dd) (svref non-strides dd))))
                (fill red-idx 0)
                (let ((acc init-v)
                      ,@(when arg-p `((best-i 0))))
                  (declare (type ,acc-lt acc)
                           ,@(when arg-p '((type fixnum best-i))))
                  ,traversal
                  ,@(when nan-skip-arg
                      `((when (%nan-p acc)
                          (error "~a: All-NaN slice encountered" ',op))))
                  (setf (aref od out-ptr)
                        ,(%cast-form res-lt (if arg-p 'best-i 'acc))))
                (when (plusp n-non)
                  (let ((dd (1- n-non)))
                    (declare (type fixnum dd))
                    (loop
                      (incf (aref non-idx dd))
                      (incf out-ptr (svref out-non-strides dd))
                      (when (< (aref non-idx dd) (svref non-sizes dd)) (return))
                      (setf (aref non-idx dd) 0)
                      (decf out-ptr (* (svref non-sizes dd)
                                       (svref out-non-strides dd)))
                      (decf dd)
                      (when (< dd 0) (return))))))))
      `(let ((d  (the (simple-array ,lt (*)) in-data))
             (od (the (simple-array ,res-lt (*)) res-data)))
         (declare (type fixnum n-red n-non red-size non-size))
         (let ((non-idx (make-array (max n-non 1) :element-type 'fixnum :initial-element 0))
               (red-idx (make-array (max n-red 1) :element-type 'fixnum :initial-element 0))
               (init-v  (the ,acc-lt ,init))
               (out-ptr res-off))
           (declare (type (simple-array fixnum (*)) non-idx red-idx)
                    (type fixnum out-ptr))
           (if (= n-red 1)
               ;; ---------- 单轴：指针 += 归约轴步长 ----------
               (let ((st (the fixnum (svref red-strides-v 0))))
                 (declare (type fixnum st))
                 (dotimes (_ non-size)
                   ,(body-form
                     `(let ((p base))
                        (declare (type fixnum p))
                        (dotimes (r red-size)
                          ,(step-form 'p 'r)
                          (incf p st))))))
               ;; ---------- 多轴：三重里程计（原样保留）----------
               (dotimes (_ non-size)
                 ,(body-form
                   `(dotimes (r red-size)
                      (let ((offset 0) (linear 0) (mult 1))
                        (declare (type fixnum offset linear mult))
                        (loop for dd fixnum from (1- n-red) downto 0 do
                          (incf offset (* (aref red-idx dd) (svref red-strides-v dd)))
                          (incf linear (* (aref red-idx dd) mult))
                          (setf mult (* mult (svref red-sizes dd))))
                        ,(step-form `(+ base offset) 'linear))
                      (when (plusp n-red)
                        (let ((dd (1- n-red)))
                          (declare (type fixnum dd))
                          (loop
                            (incf (aref red-idx dd))
                            (when (< (aref red-idx dd) (svref red-sizes dd)) (return))
                            (setf (aref red-idx dd) 0)
                            (decf dd)
                            (when (< dd 0) (return))))))))))))))

(defmacro %kernel-small-general (op)
  "路径 3 内的小整型通用内核（不按 in-lt × res-lt 特化，每算子仅展开一份）。

   三层分离约定：类型特化内核只服务 4 种存储级 dtype；int16/int8/uint8/uint16
   属逻辑级 dtype，读取经通用 aref（无 the 特化）、累加器按算子语义
   （sum/prod 提升至 int64，max/min 用输入 dtype 极值初始化），
   写出经 vt-cast 按结果 dtype 转换。正确性由本内核兜底，
   与特化内核遵循同一算子语义；连续性/特化只影响性能。

   单轴（n-red = 1）同样走指针递增子路径，理由与收益见 `%KERNEL-GENERAL`。"
  (let* ((arg-p (%op-arg-p op))
         (base  (%op-base op))
         (init-v
           (ecase base
             (:sum  0)
             (:prod 1)
             (:all  1)
             (:any  0)
             (:max  `(%small-int-extreme (vt-dtype tensor) :min))
             (:min  `(%small-int-extreme (vt-dtype tensor) :max)))))
    ;; STEP-FORM 是生成期函数，理由见 %KERNEL-GENERAL 的同名注释。
    (flet ((step-form (off lin)
             `(let ((v (aref d (the fixnum ,off))))
                ,(ecase base
                   (:sum  `(incf acc v))
                   (:prod `(setf acc (* acc v)))
                   (:all  `(when (zerop v) (setf acc 0)))
                   (:any  `(when (/= v 0) (setf acc 1)))
                   (:max  (if arg-p
                              `(when (> v acc) (setf acc v best-i ,lin))
                              `(when (> v acc) (setf acc v))))
                   (:min  (if arg-p
                              `(when (< v acc) (setf acc v best-i ,lin))
                              `(when (< v acc) (setf acc v))))))))
      `(let ((d  in-data)
             (od res-data))
       (declare (type fixnum n-red n-non red-size non-size))
       (let ((non-idx (make-array (max n-non 1) :element-type 'fixnum :initial-element 0))
             (red-idx (make-array (max n-red 1) :element-type 'fixnum :initial-element 0))
             (init-v  ,init-v)
             (out-ptr res-off))
         (declare (type (simple-array fixnum (*)) non-idx red-idx)
                  (type fixnum out-ptr))
         (dotimes (_ non-size)
             (let ((base-idx in-off))
               (declare (type fixnum base-idx))
               (dotimes (dd n-non)
                 (incf base-idx (* (aref non-idx dd) (svref non-strides dd))))
               (fill red-idx 0)
               (let ((acc init-v)
                     ,@(when arg-p `((best-i 0))))
                 (declare ,@(when arg-p '((type fixnum best-i))))
                 (if (= n-red 1)
                     (let ((p (the fixnum base-idx))
                           (st (the fixnum (svref red-strides-v 0))))
                       (declare (type fixnum p st))
                       (dotimes (r red-size)
                         ,(step-form 'p 'r)
                         (incf p st)))
                     (dotimes (r red-size)
                       (let ((offset 0) (linear 0) (mult 1))
                         (declare (type fixnum offset linear mult))
                         (loop for dd fixnum from (1- n-red) downto 0 do
                           (incf offset (* (aref red-idx dd) (svref red-strides-v dd)))
                           (incf linear (* (aref red-idx dd) mult))
                           (setf mult (* mult (svref red-sizes dd))))
                         ,(step-form `(+ base-idx offset) 'linear))
                       (when (plusp n-red)
                         (let ((dd (1- n-red)))
                           (declare (type fixnum dd))
                           (loop
                             (incf (aref red-idx dd))
                             (when (< (aref red-idx dd) (svref red-sizes dd)) (return))
                             (setf (aref red-idx dd) 0)
                             (decf dd)
                             (when (< dd 0) (return)))))))
                 ;; 本输出元素写回（在 acc 作用域内）
                 (setf (aref od out-ptr)
                       ,(if arg-p
                            `(vt-cast best-i final-out-dtype)
                            `(vt-cast acc final-out-dtype))))
               ;; non-idx 进位
               (when (plusp n-non)
                 (let ((dd (1- n-non)))
                   (declare (type fixnum dd))
                   (loop
                     (incf (aref non-idx dd))
                     (incf out-ptr (svref out-non-strides dd))
                     (when (< (aref non-idx dd) (svref non-sizes dd)) (return))
                     (setf (aref non-idx dd) 0)
                     (decf out-ptr (* (svref non-sizes dd)
                                      (svref out-non-strides dd)))
                     (decf dd)
                     (when (< dd 0) (return))))))))))))
;;; ============================================================
;;; 统一生成宏
;;; ============================================================
(defmacro def-vt-reduce (name op)
  "为算子 op 生成函数 vt-<name>。
   执行层选路：存储级 dtype（4 种）→ in-et × res-lt 类型特化内核；
   小整型逻辑 dtype（4 种）→ %kernel-small-general 通用内核（路径 3 结构）。
   路径 1/2/3 的输出对同一语义必须一致；连续性只影响性能。"
  (let (;; 公开名由 DEF-VT-REDUCE-FACADE 生成，这里不需要 FN-NAME
        ;; 宏生成的函数体改名为内部实现，公开名由 DEF-VT-REDUCE-FACADE
        ;; 生成（唯一的一个 DEFUN），复数分派就在那个门面里。这样
        ;;   · 公开符号只有一个定义，重载任何单个文件都不会丢复数支持；
        ;;   · 复数分支需要「把变换后的实参再喂给实数实现」（all/any 走
        ;;     掩码）时，可以直接调 %REDUCE-<NAME>，不需要 %CX-ORIG 快照。
        (impl-name (intern (format nil "%%REDUCE-~a" name)))
        (arg-p   (%op-arg-p op)))
    (flet ((dispatch (kernel-macro &key small-int-p)
             `(cond
                ,@(when small-int-p
                    `(((member in-et +small-int-ets+ :test #'equal)
                       (%kernel-small-general ,op))))
                ,@(loop for lt in +kernel-lts+
                        collect
                        `((equal in-et ',lt)
                          (cond
                            ,@(loop for rlt in +kernel-lts+
                                    collect
                                    `((equal res-lt ',rlt)
                                      (,kernel-macro ,op ,lt ,rlt)))
                            ;; all/any 的累加器恒为 0/1，窄整型不会溢出；内核宏
                            ;; 对 res-lt 全参数化，按**字面量** res-lt 生成实例
                            ;; （:bool 的物理类型是 (unsigned-byte 8)，与 :uint8
                            ;; 同格；写死 (signed-byte 8) 会让内核里的
                            ;; `(the (simple-array …))` 断言与真实缓冲区不符）。
                            ;; sum/prod 等需要大累加域的算子不开放此路径。
                            ,@(loop for rlt in +small-int-lts+
                                    collect
                                    `((and (member ',op '(:all :any))
                                           (equal res-lt ',rlt))
                                      (,kernel-macro ,op ,lt ,rlt)))
                            (t (%reduce-dtype-error (format nil "vt-~a" ',name) (vt-dtype tensor) final-out-dtype)))))
                (t (error "unsupported input dtype ~a" in-et)))))
      `(defun ,impl-name (tensor &key axis keepdims dtype out)
         ,(format nil "沿 AXIS 归约（~a 算子）；AXIS 为 NIL 时归约全部元素。
  dtype 语义（§4.2 H3「严格相等」）：结果 dtype = 显式 :dtype，否则按输入提升
  （含 init-val 类型影响）；**不由 out 决定**，out 必须精确匹配结果 shape/dtype。
  空归约区返回该算子的单位元（sum→0 / prod→1 / all→t / any→nil …）。
  实现在存储级 dtype 上做类型特化，连续性只影响性能、不影响语义。"
                   (case op (:sum "求和") (:prod "求积") (:max "最大值")
                         (:min "最小值") (:all "逻辑与") (:any "逻辑或")
                         (:nansum "忽略 NaN 求和") (:nanprod "忽略 NaN 求积")
                         (:nanmax "忽略 NaN 最大值") (:nanmin "忽略 NaN 最小值")
                         (:argmax "最大值的下标") (:argmin "最小值的下标")
                         (:nanargmax "忽略 NaN 的最大值下标")
                         (:nanargmin "忽略 NaN 的最小值下标")
                         (t (string-downcase op))))
         (declare (type (or null fixnum list) axis)
                  (type (or null vt) out))
         ;; 入口归一（数组 API：list/vector/标量均应可归约）
         (setf tensor (ensure-vt tensor))
         (with-float-safe
           (let* ((in-shape (vt-shape tensor))
                  (rank (length in-shape))
                  (axes (vt-normalize-axes axis rank))
                  (global (null axes))
                  (out-shape
                    (cond ((and global (not keepdims)) nil)
                          (global (make-list rank :initial-element 1))
                          ((not keepdims)
                           (loop for d in in-shape for i fixnum from 0
                                 unless (member i axes) collect d))
                          (t (loop for d in in-shape for i fixnum from 0
                                   collect (if (member i axes) 1 d))))))
             ;; ---- :out 硬契约（统一原语，§4.2）----
             ;; H5（:dtype 与 :out 冲突）→ H1–H4（类型/形状/可写）。
             ;; 与 vt-map / vt-einsum 共用同一实现，杜绝多份检查漂移。
             (vt-check-out-dtype-consistency
              (format nil "vt-~a" ',name) dtype out)
             (let* ((axis-size (if axes
                                   (reduce #'* (mapcar (lambda (a) (nth a in-shape)) axes)
                                           :initial-value 1)
                                   (reduce #'* in-shape :initial-value 1)))
                    (in-data (vt-data tensor))
                    (in-off  (vt-offset tensor))
                    (in-et   (array-element-type in-data))
                    (in-size (vt-size tensor))
                    ;; ---- 结果 dtype（§4.2 H3「严格相等」）----
                    ;; compute-dtype 是「按输入提升后的自然结果 dtype」，**不由 out 决定**；
                    ;; final-out-dtype = 显式 :dtype 优先，否则取 compute-dtype。
                    ;; out 的 dtype 必须精确等于 final-out-dtype，否则 vt-check-out 报错
                    ;; —— 「算到临时缓冲再 cast 写入 out」的解耦路径已被该裁决废弃。
                    (compute-dtype (%op-out-dtype ,op (vt-dtype tensor)))
                    (final-out-dtype (or dtype compute-dtype))
                    (res-lt (%dtype->lt final-out-dtype))
                    ;; out 给出时统一入口校验（含 dtype 严格相等与可写性）；
                    ;; 未给出时新建。
                    (res (if out
                             (vt-check-out out out-shape final-out-dtype
                                           :op-name (format nil "vt-~a" ',name))
                             (make-vt out-shape 0 :dtype final-out-dtype)))
                    (res-data (vt-data res))
                    (res-off  (vt-offset res)))
               (declare (fixnum rank axis-size in-size))
               (unless res-lt
                 (%reduce-dtype-error (format nil "vt-~a" ',name) (vt-dtype tensor) final-out-dtype))
               ;; ---- 空归约语义（numpy 对齐，v0.3.6 起）----
               ;; numpy 2.1.3 实测（修正旧 §5 表中 mean/amax 行的误记）：
               ;;   * 输出为空（size=0，如 (3,0) axis=0）→ 所有算子直接返回空结果；
               ;;   * 输出非空且归约区为空：
               ;;     - max/min/nanmax/nanmin → ValueError（zero-size array to
               ;;       reduction operation ... which has no identity），
               ;;       取代 v0.3.5 的 NaN 填充约定；
               ;;     - argmax/argmin/nanargmax/nanargmin → ValueError（attempt
               ;;       to get argmax of an empty sequence）——仅在输出非空时报；
               ;;     - sum/prod/all/any（含 nan 变体）有单位元 → 填充单位元
               ;;       （sum→0、prod→1、all→1、any→0）。
               (when (or (zerop axis-size) (zerop in-size))
                 (cond
                   ;; 1) 输出为空：直接返回空结果
                   ((zerop (vt-shape-to-size out-shape))
                    (return-from ,impl-name res))
                   ;; 2) arg 族：输出非空 → 报错（numpy 语义）
                   ,@(when arg-p
                       `((t (error "vt-~a: attempt to get arg~a of an empty sequence（numpy 语义：输出非空且归约区为空）"
                                   ',name ,(if (member op '(:argmin :nanargmin))
                                               "min" "max")))))
                   ;; 3) max/min 族：输出非空 → 报错（numpy 语义，取代旧 NaN 填充约定）
                   ,@(when (member (%op-base op) '(:max :min))
                       `((t (error "vt-~a: zero-size array to reduction operation ~a which has no identity（numpy 语义：输出非空且归约区为空）"
                                   ',name ,(if (eq (%op-base op) :max)
                                               "maximum" "minimum")))))
                   ;; 4) 单位元族：填充单位元（%op-init 提供编译期常量）
                   (t
                    (let ((lt (%et->lt in-et)))
                      (vt-fill res
                               (cond
                                 ,@(loop for rlt in +kernel-lts+
                                         collect
                                         `((equal res-lt ',rlt)
                                           (cond
                                             ,@(loop for l in +all-lts+
                                                     collect
                                                     `((equal lt ',l)
                                                       ,(%op-init op l rlt)))
                                             (t 0))))
                                 ;; all/any 的窄整型输出（:bool 的物理类型
                                 ;; 也在这一格里）——单位元与 int64 相同
                                 ;; （all→1 / any→0）
                                 ((and (member ',op '(:all :any))
                                       (member res-lt +small-int-lts+ :test #'equal))
                                  (cond
                                    ,@(loop for l in +all-lts+
                                            collect
                                            `((equal lt ',l)
                                              ,(%op-init op l '(signed-byte 64))))
                                    (t 0)))
                                 (t 0)))
                      (return-from ,impl-name res)))))
               ;; ---- 主分派 ----
               ;; 路径 1：全归约（只服务存储级 dtype；窄整型由路径 3 兜底）。
               ;; 路径 2：沿轴归约，条件是「归约轴在 shape 里连成一段」——
               ;;         单轴与多轴、存储级与窄整型都收在这一条 clause 里，
               ;;         具体内核由 %CONTIG-AXIS-CLAUSE 决定。
               ;; 路径 3：通用回退（任意 strides / 不连续轴 / arg 族窄整型）。
               (cond
                 ;; 路径 1：连续 + 全局 + 存储级 dtype
                 ((and global (vt-contiguous-p tensor)
                       (not (member in-et +small-int-ets+ :test #'equal)))
                  ,(dispatch '%kernel-global))
                 ;; 路径 2：连续 + 归约轴连成一段（单轴或多轴，含窄整型）。
                 ;; 选路细节（几何条件、内核、门槛）全在 %CONTIG-AXIS-CLAUSE
                 ;; 里，模板只留一行 —— 这里的嵌套反引号已经有四层，
                 ;; 再往模板里塞代码生成内容只会制造括号事故。
                 ,@(%contig-axis-clause op arg-p #'dispatch)

                 ;; 路径 3：通用回退（含小整型 %kernel-small-general）
                 (t
                  (let* ((global-red  (null axes))
                         (eff-red-axes (if global-red
                                           (loop for i below rank collect i)
                                           axes))
                         (eff-non-axes (if global-red
                                           nil
                                           (loop for i below rank
                                                 unless (member i axes) collect i)))
                         (in-strides  (vt-strides tensor))
                         (out-strides (vt-strides res))         ; ★ 新增
                         (in-shape-vec   (coerce in-shape 'simple-vector))
                         (in-strides-vec (coerce in-strides 'simple-vector))
                         (red-axes (coerce eff-red-axes 'simple-vector))
                         (non-axes (coerce eff-non-axes 'simple-vector))
                         (n-red (length eff-red-axes))
                         (n-non (- rank n-red))
                         (red-sizes (map 'vector (lambda (a) (svref in-shape-vec a))
                                         red-axes))
                         (red-strides-v (map 'vector (lambda (a) (svref in-strides-vec a))
                                             red-axes))
                         (non-sizes (map 'vector (lambda (a) (svref in-shape-vec a))
                                         non-axes))
                         (non-strides (map 'vector (lambda (a) (svref in-strides-vec a))
                                           non-axes))
                         (out-non-strides
                           (coerce
                            (unless global-red
                              (if keepdims
                                  (loop for a in eff-non-axes
                                        collect (nth a out-strides))
                                  (loop for a in eff-non-axes
                                        for out-i = (loop for i below a
                                                          count (not (member i axes)))
                                        collect (nth out-i out-strides))))
                            'simple-vector))
                         (red-size (reduce #'* red-sizes :initial-value 1))
                         (non-size (reduce #'* non-sizes :initial-value 1)))
                    (declare (fixnum n-red n-non red-size non-size))
                    ,(dispatch '%kernel-general :small-int-p t))))
               ;; 主分派结束：res 即最终结果（out 存在时已就地写入并返回同一对象）。
               ;; `:bool` 输出统一收口：内核里「直接写字节」的那条路径会把计数
               ;; （2、3…）原样落进布尔缓冲区，见 %BOOL-CLAMP! 的文档。
               (when (eq (vt-dtype res) :bool) (%bool-clamp! res))
               res)))))))

;;; ============================================================
;;; 归约族定义
;;; ============================================================

(defmacro def-vt-reduce-facade (name op &key fast)
  "为 DEF-VT-REDUCE 生成的 %REDUCE-<NAME> 补一个**唯一**的公开 DEFUN。
   复数入参在此分派；实数路径原样转给实现函数。

   FAST（可选）是一个 5 参函数 (TENSOR AXIS KEEPDIMS DTYPE OUT) → 结果或 NIL，
   在门面最前面尝试。这样「全归约快路径」不必覆盖公开符号（§16.32 禁止
   靠加载顺序覆盖），也不需要在宏里塞算子专属的 dtype 规则。"
  (let ((fn-name (intern (format nil "VT-~a" name)))
        (impl-name (intern (format nil "%%REDUCE-~a" name))))
    `(defun ,fn-name (tensor &key axis keepdims dtype out)
       ,(format nil "沿 AXIS 归约；复数输入的分派入口（实现在 %REDUCE-~a）。"
                name)
       (declare (type (or null fixnum list) axis)
                (type (or null vt) out))
       (setf tensor (ensure-vt tensor))
       ,@(when fast
           `((let ((fast-result (funcall ,fast tensor axis keepdims dtype out)))
               (when fast-result (return-from ,fn-name fast-result)))))
       (when (%cx-any-p tensor)
         (return-from ,fn-name
           (%cx-reduce-dispatch ,op ,(string fn-name) (function ,impl-name)
                                tensor axis keepdims dtype out)))
       (,impl-name tensor :axis axis :keepdims keepdims
                   :dtype dtype :out out))))

(def-vt-reduce sum  :sum)
(def-vt-reduce-facade sum :sum)
(def-vt-reduce prod :prod)
(def-vt-reduce-facade prod :prod)
(def-vt-reduce amax :max)
(def-vt-reduce-facade amax :max)
(def-vt-reduce amin :min)
(def-vt-reduce-facade amin :min)
(def-vt-reduce all  :all)
(def-vt-reduce-facade all :all)
(def-vt-reduce any  :any)
(def-vt-reduce-facade any :any)

(def-vt-reduce nansum  :nansum)

(defun %nansum-fast (tensor axis keepdims dtype out)
  "`VT-NANSUM` 的全归约快路径：单趟 `%NAN-SUM-COUNT`。
   不适用时返回 NIL，由门面继续走通用实现。

   为什么需要它：生成版只能走通用 `%OP-STEP` 循环 —— 每元素一次 `%NAN-P`
   调用 + odometer 逐维取址。1M double 实测 **8.9 ms**，而同族
   `VT-NANMEAN` 早就有单趟快路径（0.7 ms）：同一个「跳过 NaN 求和」，
   两条路差 12 倍。"
  (let* ((v (ensure-vt tensor))
         (in-dt (vt-dtype v))
         (rdt (or dtype in-dt)))
    (when (and (%nan-fast-p axis keepdims rdt)
               (eq rdt in-dt)
               (member in-dt '(:float32 :float64)))
      (multiple-value-bind (sum c) (%nan-sum-count (%nan-prepare v rdt) rdt)
        (declare (ignore c))
        (%nan-scalar-result out
                            (if keepdims
                                (make-list (length (vt-shape v)) :initial-element 1)
                                nil)
                            rdt sum "VT-NANSUM")))))

(def-vt-reduce-facade nansum :nansum :fast #'%nansum-fast)
(def-vt-reduce nanprod :nanprod)
(def-vt-reduce-facade nanprod :nanprod)
(def-vt-reduce nanmax  :nanmax)
(def-vt-reduce-facade nanmax :nanmax)
(def-vt-reduce nanmin  :nanmin)
(def-vt-reduce-facade nanmin :nanmin)

(def-vt-reduce argmax    :argmax)
(def-vt-reduce-facade argmax :argmax)
(def-vt-reduce argmin    :argmin)
(def-vt-reduce-facade argmin :argmin)
(def-vt-reduce nanargmax :nanargmax)
(def-vt-reduce-facade nanargmax :nanargmax)
(def-vt-reduce nanargmin :nanargmin)
(def-vt-reduce-facade nanargmin :nanargmin)


;;; ------------------------------------------------------------------
;;; 判定算子（具名 + 内联）
;;;
;;; 类型声明（性能）：这三个函数原本以 lambda 形式交给 vt-map，
;;; 循环体里没有任何类型信息（泛型 aref + 装箱 funcall + 泛型 cast），
;;; 而结果 dtype 固定 :bool（物理 (unsigned-byte 8)），正落在
;;; %vt-mask1-fast 的「窄整型输出」矩阵
;;; （double/single/int64/int32 进 → (unsigned-byte 8) 出）内。
;;; 改成具名 inline 算子后即可命中该特化循环。
;;; ------------------------------------------------------------------
(declaim (inline %op-isfinite %op-isinf %op-isnan))

(defun %op-isfinite (x) (if (and (not (%nan-p x)) (not (%inf-p x))) 1 0))

(defun %op-isinf (x) (if (%inf-p x) 1 0))

(defun %op-isnan (x) (if (%nan-p x) 1 0))

(defun vt-isclose (t1 t2 &key (rtol 1e-5) (atol 1e-8) out)
  "逐元素判断 |a - b| <= atol + rtol*|b|，返回 **:bool** 布尔张量（§17）。
   v0.4.x 修复两点：
     1) 公式原用 max(|a|,|b|)，与 numpy.isclose 的 |b| 不一致，已对齐；
     2) 结果 dtype 原误为 :float64，违反「比较返回布尔」，已修正。
   NaN 恒不接近（numpy 默认 equal_nan=False）；±Inf 仅与相等的 ±Inf 接近。
   RTOL/ATOL 缺省 1e-5 / 1e-8（float64 计算精度，对标 numpy 内部实现）。

   性能：两输入连续、同形、同元素类型（double/single/int64/int32）且
   out 不与输入重叠时走特化内核（RTOL/ATOL 提为循环外局部变量）；
   其余情形回退 vt-map 通用路径，结果逐位相同。"
  (with-float-safe
    (let* ((a0 (ensure-vt t1)) (b0 (ensure-vt t2))
           (out-shape (vt-broadcast-shapes (vt-shape a0) (vt-shape b0)))
           (res (if out
                    (vt-check-out out out-shape :bool :op-name "vt-isclose")
                    (make-vt out-shape 0 :dtype :bool))))
      ;; 广播标量先无损对齐（同 `%MASK-ALIGN`）：`:bool` 结果的种类秩是 -1，
      ;; `%WEAK-CAST1` 那套判据够不着这里，f32 标量 + f64 数组会让内核的
      ;; 「两输入同一元素类型」前提落空。
      (multiple-value-bind (a b) (%mask-align a0 b0)
        (macrolet ((close-kernel (lt)
                     `(let ((od (the (simple-array (unsigned-byte 8) (*)) (vt-data res)))
                            (d0 (the (simple-array ,lt (*)) (vt-data a)))
                            (d1 (the (simple-array ,lt (*)) (vt-data b)))
                            (rt (coerce rtol 'double-float))
                            (at (coerce atol 'double-float))
                            (n (the fixnum (vt-size res)))
                            (p0 (the fixnum (vt-offset a)))
                            (p1 (the fixnum (vt-offset b)))
                            ;; SIZE=1 的输入按 stride 0 读（广播标量）
                            (s0 (if (= (vt-size a) 1) 0 1))
                            (s1 (if (= (vt-size b) 1) 0 1)))
                        (declare (type (simple-array (unsigned-byte 8) (*)) od)
                                 (type (simple-array ,lt (*)) d0 d1)
                                 (type double-float rt at)
                                 (type fixnum n p0 p1 s0 s1))
                        (dotimes (i n)
                          (declare (type fixnum i))
                          (let* ((x (coerce (aref d0 p0) 'double-float))
                                 (y (coerce (aref d1 p1) 'double-float)))
                            (setf (aref od i)
                                  (cond ((or (%nan-p x) (%nan-p y)) 0)
                                        ((or (%inf-p x) (%inf-p y)) (if (= x y) 1 0))
                                        (t (if (<= (abs (- x y))
                                                   (+ at (* rt (abs y))))
                                               1 0)))))
                          (incf p0 s0) (incf p1 s1)))))
          (let ((et (array-element-type (vt-data a))))
            (when (and (eq (vt-dtype res) :bool)
                       (equal (array-element-type (vt-data res)) '(unsigned-byte 8))
                       (eq (vt-offset res) 0)
                       (equal (vt-strides res) (vt-compute-strides out-shape))
                       ;; 每个输入要么是 SIZE=1 的广播标量（循环里按 stride 0 读），
                       ;; 要么是「连续 + 与结果同形」。此前一律要求同形，
                       ;; `(vt-isclose 1M数组 0.5d0)` 于是被挡在门外：
                       ;; 684 ms（numpy 4 ms），且与同 dtype 的数组版差 137 倍。
                       (or (= (vt-size a) 1)
                           (and (vt-contiguous-p a) (equal (vt-shape a) out-shape)))
                       (or (= (vt-size b) 1)
                           (and (vt-contiguous-p b) (equal (vt-shape b) out-shape)))
                       (equal et (array-element-type (vt-data b)))
                       (member et (list 'double-float 'single-float
                                        '(signed-byte 64) '(signed-byte 32))
                               :test #'equal)
                       ;; 别名（out 与输入重叠）交给 vt-map 的快照机制
                       (not (and out (or (%vt-views-overlap-p out a)
                                         (%vt-views-overlap-p out b)))))
              (cond ((equal et 'double-float)     (close-kernel double-float))
                    ((equal et 'single-float)     (close-kernel single-float))
                    ((equal et '(signed-byte 64)) (close-kernel (signed-byte 64)))
                    ((equal et '(signed-byte 32)) (close-kernel (signed-byte 32))))
              (return-from vt-isclose res))))))
    (vt-map (lambda (a b)
              (let ((fa (vt-cast a :float64)) (fb (vt-cast b :float64)))
                (cond ((or (%nan-p fa) (%nan-p fb)) 0)
                      ((or (%inf-p fa) (%inf-p fb)) (if (= fa fb) 1 0))
                      (t (if (<= (abs (- fa fb))
                                 (+ atol (* rtol (abs fb))))
                             1 0)))))
            t1 t2 :dtype :bool :out out)))

(defun vt-allclose (t1 t2 &key (rtol 1e-5) (atol 1e-8))
  "判断两个张量在 RTOL/ATOL 容差下是否全部相等（对标 numpy.allclose），
   返回 **Lisp 布尔值**（numpy 返回 Python bool，不是 0-d 数组）。
   判据直接取 `VT-ITEM` 对 `:bool` 张量的解包结果（T/NIL，§17.8），
   不是和 1.0d0 比大小 —— 后者对任何非 1 的数值都会静默给 NIL，
   把「0/1 承载」的假设固化进调用方。"
  (vt-item (vt-all (vt-isclose t1 t2 :rtol rtol :atol atol))))

(defun vt-isfinite (vt &key out)
  "逐元素判断是否有限（既非 NaN 也非 ±Inf），返回 **:bool** 布尔张量。
      dtype 固定 :bool（对标 numpy.isfinite，CONVENTIONS §17）。"
  (when (%cx-any-p vt)
    (return-from vt-isfinite
      (vt-fast-map (function %cx-finite-flag) (ensure-vt vt)
                   :out out :dtype :bool)))
  (vt-fast-map #'%op-isfinite vt :dtype :bool :out out))

(defun vt-isinf (vt &key out)
  "逐元素判断是否为 ±Inf，返回 **:bool** 布尔张量。dtype 固定 :bool。"
  (when (%cx-any-p vt)
    (return-from vt-isinf
      (vt-fast-map (function %cx-inf-flag) (ensure-vt vt)
                   :out out :dtype :bool)))
  (vt-fast-map #'%op-isinf vt :dtype :bool :out out))

(defun vt-isnan (vt &key out)
  "逐元素判断是否为 NaN，返回 **:bool** 布尔张量。dtype 固定 :bool。
   NaN 判定与 dtype 无关：整数/布尔输入恒为 False（numpy 同样如此，
   整数数组不可能含 NaN，只是本库不为此报错）。"
  (when (%cx-any-p vt)
    (return-from vt-isnan
      (vt-fast-map (function %cx-nan-flag) (ensure-vt vt)
                   :out out :dtype :bool)))
  (vt-fast-map #'%op-isnan vt :dtype :bool :out out))

;;; ------------------------------------------------------------------
;;; 均值 / 方差 / 标准差
;;; ------------------------------------------------------------------

(defun %get-axes-count (axis rank shape)
  (let* ((axes (vt-normalize-axes axis rank))
         (count (if axes (reduce #'* (mapcar (lambda (a)
                                               (nth a shape))
                                             axes)
                                 :initial-value 1)
                    (reduce #'* shape :initial-value 1))))
    (values axes count)))

(defun vt-average (tensor &rest args)
  "加权平均：sum(tensor * weights) / sum(weights)。对标 numpy.average。

  WEIGHTS 缺省（不传或传 NIL）→ 等权平均，等价 numpy 的 `weights=None`，
  即 `(vt-average a)` ≡ `(vt-mean a)`。此时直接走均值内核，不额外构造
  全 1 权重张量（v0.4.2 对齐：原实现把 weights 定为必填，`(vt-average a)`
  会报 invalid number of arguments，与 numpy 的 `weights=None` 不符）。

  为什么用 &REST 而不是 &OPTIONAL：`&optional` 紧跟 `&key` 时，CL 规定
  关键字实参可能被可选参数吞掉 —— `(vt-average a :axis 0)` 会把 `:axis`
  当成 WEIGHTS、再把 `0` 当成游离的关键字而报
  「odd number of &KEY arguments」。用 &REST 先摘掉位置 weights 再转发，
  两种调用形态都成立：
     (vt-average a)                   等权
     (vt-average a w)                 位置 weights（历史 API）
     (vt-average a :axis 0)           等权 + 轴
     (vt-average a w :axis 0)         位置 weights + 轴
  注：vt-params-audit 会把本函数标为「用 &REST 吞参数」，这是上述兼容的
  有意代价，不是 §6.2 的疏漏。

  dtype 语义（§4.2 H3「严格相等」）：
    结果 dtype 由「输入提升 + 显式 :dtype」决定，**不由 out 决定**。
    out 的 dtype 必须精确等于结果 dtype，否则报错。
    numpy 的 average 对整型输入会提升到 float64（本库一致）。"
  (let ((weights nil))
    (when (and args (not (keywordp (first args))))
      (setf weights (pop args)))
    ;; 复数分派：原先 complex.lisp 用同名 defun 覆盖本函数并转发
    ;; 回来（%cx-orig），重载本文件就会把复数静默送进实数内核。
    ;;
    ;; 语义保持既有契约（CONVENTIONS §16.11）：无参数的复数 average 就是
    ;; vt-mean（vt-mean 本身支持复数，走 %average-impl 的「等权」分支）；
    ;; 带 weights/axis 的复数路径尚未验收，显式报错而不是猜。
    (when (and (%cx-any-p tensor) args)
      (error "vt-average: 复数路径不支持参数 ~a（CONVENTIONS §16.11）" args))
    (apply #'%average-impl tensor weights args)))

(defun %average-impl (tensor weights &key axis keepdims dtype out)
  "vt-average 的实现体（weights 已由外层归一：NIL 表示等权）。"
  ;; weights 缺省 → 等权（numpy: weights=None）。走 vt-mean 既省一次全 1 张量
  ;; 与一次逐元素乘法，又天然继承 axis/keepdims/dtype/out 的同一套契约。
  (setf tensor (ensure-vt tensor))
  (when weights (setf weights (ensure-vt weights)))
  (when (null weights)
    (return-from %average-impl
      (vt-mean tensor :axis axis :keepdims keepdims :dtype dtype :out out)))
  (with-float-safe
    (let ((a-shape (vt-shape tensor))
          (w-shape (vt-shape weights))
          (eff weights))
      (cond (axis (let* ((rank (length a-shape))
                         (ax (vt-normalize-axis axis rank))
                         (ax-size (nth ax a-shape)))
                    (unless (and (= (length w-shape) 1)
                                 (= (first w-shape) ax-size))
                      (error "1D weights expected when axis is specified"))
                    (setf eff (vt-reshape weights (loop for i below rank
                                                        collect (if (= i ax) ax-size 1))))))
            (t (unless (equal w-shape a-shape)
                 (error "weights must have same shape as a when axis is nil"))))
      (let* ((prod (vt-map #'* tensor eff))
             (weighted-sum (vt-sum prod :axis axis :keepdims keepdims))
             (sum-weights (vt-item (vt-sum weights)))
             (in-dtype (vt-dtype weighted-sum))
             (need-promote (member in-dtype '(:bool :int32 :int64 :int16 :int8
                                             :uint8 :uint16)))
             ;; ---- 结果 dtype：输入提升 + 显式 :dtype，不由 out 决定 ----
             (final-dtype (cond (dtype dtype)
                                (need-promote :float64)
                                (t in-dtype)))
             ;; out 硬契约：在计算开始前一次性校验（形状/dtype 严格相等/可写），
             ;; 之后 out 仅作写入目标，绝不下传给内部中间结果（避免 H5 误报）。
             (out-shape (vt-shape weighted-sum))
             (nan-val (vt-get-nan final-dtype))
             (scalar-divisor (coerce sum-weights (if (eq final-dtype :float32)
                                                     'single-float 'double-float))))
        (when out
          (vt-check-out out out-shape final-dtype :op-name "vt-average"))
        (cond ((%nan-p sum-weights)
               (cond (out (vt-fill out nan-val) out)
                     (t (vt-full out-shape nan-val :dtype final-dtype))))
              ((zerop sum-weights) (error "Weights sum to zero"))
              (t (vt-map (lambda (s) (/ s scalar-divisor))
                         weighted-sum :dtype final-dtype :out out)))))))

(defun vt-mean (tensor &key axis keepdims dtype out)
  "算术平均（对标 numpy.mean）。
  dtype 语义（§4.2 H3「严格相等」）：结果 dtype = 显式 :dtype，否则按输入提升
  （:float32 → :float32，其余 → :float64，均值恒为浮点）。**不由 out 决定**；
  out 必须精确匹配结果 shape/dtype。空归约区结果为 NaN。"
  (setf tensor (ensure-vt tensor))
  (when (%cx-any-p tensor)
    (return-from vt-mean (%cx-op-mean tensor :axis axis :keepdims keepdims :dtype dtype :out out)))
  (let* ((shape (vt-shape tensor))
         (rank (length shape)))
    (multiple-value-bind (axes count) (%get-axes-count axis rank shape)
      (let* ((compute-dtype (if (eq (vt-dtype tensor) :float32) :float32 :float64))
             ;; ---- 结果 dtype：输入提升 + 显式 :dtype，**不由 out 决定** ----
             ;; 用户裁决（§4.2 H3「严格相等」）：out 的 dtype 必须精确等于
             ;; 结果 dtype。旧有的「按输入提升计算、最后 cast 写入 out」解耦
             ;; 路径已弃用（exec-dtype 恒等于 final-dtype，write-out 恒为假）。
             (final-dtype (or dtype compute-dtype))
             (exec-dtype final-dtype))
        ;; 用户 out 的硬契约在此处校验一次（H1–H4：形状/可写/dtype 严格相等），
        ;; 之后 out 只作为「写入目标」使用，绝不再作为内部中间结果的容器下传，
        ;; 否则 vt-sum 的 H5（:dtype 与 :out 一致性）会先于本函数的 H3 触发，
        ;; 报出令人困惑的 "vt-SUM: ..." 错误信息。
        (when out
          (vt-check-out out
                        (if keepdims
                            (loop for d in shape for i below rank
                                  collect (if (or (null axes) (member i axes)) 1 d))
                            (loop for d in shape for i below rank
                                  unless (or (null axes) (member i axes)) collect d))
                        final-dtype :op-name "vt-mean"))
        (when (= count 0)
          (let ((nan (vt-get-nan exec-dtype))
                (out-shape (if keepdims
                               (loop for d in shape
                                     for i below rank
                                     collect (if (or (null axes) (member i axes)) 1 d))
                               (loop for d in shape
                                     for i below rank
                                     unless (or (null axes) (member i axes))
                                       collect d))))
            (return-from vt-mean
              (cond (out (vt-fill out nan) out)
                    (t (vt-full out-shape nan :dtype exec-dtype))))))
        (let* ((sum-result (vt-sum tensor :axis axes :keepdims keepdims
                                   :dtype exec-dtype))
               (div (coerce count (if (eq exec-dtype :float32)
                                      'single-float 'double-float))))
          (vt-map (lambda (s) (/ s div))
                  sum-result :dtype exec-dtype :out out))))))

;;; (x−mean)² 的具名内核。两处声明分列 df/sf：`vt-fast-map` 只内联
;;; `(function <符号>)` 字面形式，闭包会退回 vt-map 的逐元素 funcall。
;; FTYPE 与 %DEF-NN-KERNEL 同因：由体推出的 `(or (member 0.0) (double-float 0.0))`
;; 把 NaN 排除在外，编译器会据此插返回值检查/做区间假设。声明成全域浮点，
;; 让「平方必然非负」这条假设不出现在类型系统里。
(declaim (inline %sq-diff-df %sq-diff-sf))
(declaim (ftype (function (t t) double-float) %sq-diff-df))
(declaim (ftype (function (t t) single-float) %sq-diff-sf))
(defun %sq-diff-df (x y)
  "方差用的 (x−y)²（double-float）。先减后乘，各一次舍入。

   参数用 COERCE 归一而不是直接声明 `(type double-float x y)`：`vt-fast-map`
   会把同一个算子编进「窄整型结果」等全部候选分支（编译期给所有分支都生成
   代码，运行期才选），其中 `(aref (simple-array (unsigned-byte 8) (*)) i)`
   与 double-float 形参的断言冲突，SBCL 对每个这样的调用点各报一条
   derived-type WARNING —— 而「零 WARNING 编译」是本库的门禁。
   两侧已是 double-float 时 `coerce` 被常量折叠成恒等，热路径不受影响。"
  (declare (optimize (speed 3) (safety 0)))
  (let ((d (- (coerce x 'double-float) (coerce y 'double-float))))
    (* d d)))

(defun %sq-diff-sf (x y)
  "方差用的 (x−y)²（single-float）。COERCE 的理由同 `%sq-diff-df`。"
  (declare (optimize (speed 3) (safety 0)))
  (let ((d (- (coerce x 'single-float) (coerce y 'single-float))))
    (* d d)))

(defun vt-var (tensor &key axis keepdims (ddof 0) dtype out)
  "方差（对标 numpy.var）。
  dtype 语义同 vt-mean（§4.2 H3「严格相等」）。DDOF 为自由度增量（缺省 0，
  即总体方差）。有效样本数 ≤ ddof 时结果为 NaN。"
  (setf tensor (ensure-vt tensor))
  (when (%cx-any-p tensor)
    (return-from vt-var (%cx-op-var tensor :axis axis :keepdims keepdims :ddof ddof :dtype dtype :out out)))
  (when (eq dtype :bool)
    ;; 拦截在 vt-- 之前：方差要算 (x - mean)²，布尔减法本身未定义（numpy 也
    ;; 拒绝），但让它透出来时错误里写的是「vt--: 布尔张量不支持减法」——
    ;; 用户从没调用 vt--，看到这条只会以为是库的 bug。
    (error "vt-var: 方差结果不能是 :bool（布尔减法未定义，numpy 同样拒绝）。省略 :dtype 或指定 :float64。"))
  (let* ((shape (vt-shape tensor))
         (rank (length shape)))
    (multiple-value-bind (axes n) (%get-axes-count axis rank shape)
      (let* ((compute-dtype (if (eq (vt-dtype tensor) :float32) :float32 :float64))
             ;; 结果 dtype 由「输入提升 + 显式 :dtype」决定，不由 out 决定
             ;; （§4.2 H3「严格相等」）。
             (final-dtype (or dtype compute-dtype))
             (exec-dtype final-dtype)
             (divisor (- n ddof))
             (out-shape (if keepdims
                            (loop for d in shape for i below rank
                                  collect (if (or (null axes) (member i axes)) 1 d))
                            (loop for d in shape for i below rank
                                  unless (or (null axes) (member i axes)) collect d)))
             (emit (lambda (result-vt)
                     ;; 统一出口：out 已在外层经 vt-check-out 校验过形状/dtype，
                     ;; 这里只做写入（dtype 必然一致，直接用 vt-copy-into）
                     (if out
                         (progn (unless (eq result-vt out)
                                  (vt-copy-into out result-vt))
                                out)
                         result-vt))))
        ;; out 硬契约：在计算开始前校验（H3 dtype 严格相等）
        (when out
          (vt-check-out out out-shape final-dtype :op-name "vt-var"))
        (cond
          ((<= divisor 0)
           ;; ddof ≥ 归约区元素数：方差无定义 → NaN（numpy 语义）
           (funcall emit (vt-full out-shape (vt-get-nan exec-dtype)
                                  :dtype exec-dtype)))
          ((null axes)
           ;; 全归约：两趟单趟扫描（sum → mean → Σ(x-mean)²），而不是
           ;; mean + sub + square + sum + div 五趟四临时。1M double 实测
           ;; 6.45 → 1.8 ms；复数侧 %CX-VAR-GLOBAL 是同一做法。
           (let* ((flat (%nan-prepare tensor exec-dtype))
                  ;; WITH-FLOAT-SAFE 必须包住：`(%NAN-P X)` 是 `(not (= x x))`，
                  ;; 而 SBCL 的 UCOMISD 遇 NaN 会置 invalid 并**触发陷阱**。
                  (total (with-float-safe (vt-item (vt-sum flat :dtype exec-dtype)))))
             (funcall emit
                      (if (with-float-safe (%nan-p total))
                          (vt-full out-shape (vt-get-nan exec-dtype) :dtype exec-dtype)
                          (let* ((nf (coerce n (if (eq exec-dtype :float32)
                                                   'single-float 'double-float)))
                                 (mean (/ total nf))
                                 (ss (%sumsq-all flat exec-dtype mean)))
                            (vt-/ (vt-full out-shape ss :dtype exec-dtype)
                                  divisor :dtype exec-dtype))))))
          (t
           (let* ((mean-val (vt-mean tensor :axis axes :keepdims t
                                     :dtype exec-dtype))
                  ;; (x−mean)² 一趟算完：原来的 (vt-square (vt-- ...)) 是两趟
                  ;; 两个全尺寸临时数组。合成一个算子后每个元素仍是「先减后乘、
                  ;; 各一次舍入」，舍入链与两趟写法逐位相同（不是近似）。
                  (sq-diff (if (eq exec-dtype :float64)
                               (vt-fast-map #'%sq-diff-df tensor mean-val
                                            :dtype exec-dtype)
                               (vt-fast-map #'%sq-diff-sf tensor mean-val
                                            :dtype exec-dtype)))
                  (sum-sq (vt-sum sq-diff :axis axes :keepdims keepdims
                                  :dtype exec-dtype))
                  (res (vt-/ sum-sq divisor :dtype exec-dtype)))
             (funcall emit res))))))))

(defun vt-std (tensor &key axis keepdims (ddof 0) dtype out)
  "标准差 sqrt(vt-var)（对标 numpy.std）。dtype 语义同 vt-var。"
  (setf tensor (ensure-vt tensor))
  (when (%cx-any-p tensor)
    (return-from vt-std (%cx-op-std tensor :axis axis :keepdims keepdims :ddof ddof :dtype dtype :out out)))
  (when (eq dtype :bool)
    (error "vt-std: 标准差结果不能是 :bool（布尔减法未定义，numpy 同样拒绝）。省略 :dtype 或指定 :float64。"))
  (let* ((compute-dtype (if (eq (vt-dtype tensor) :float32) :float32 :float64))
         ;; 结果 dtype 同 vt-mean/vt-var：输入提升 + 显式 :dtype，不由 out 决定。
         (final-dtype (or dtype compute-dtype))
         (exec-dtype final-dtype))
    ;; 先做一次 out 硬契约校验（形状/dtype 严格相等/可写），让错误信息以
    ;; "vt-std" 开头，而不是透出内部 vt-var 的报错。
    (when out
      (let* ((shape (vt-shape tensor))
             (rank (length shape)))
        (multiple-value-bind (axes count) (%get-axes-count axis rank shape)
          (declare (ignore count))
          (vt-check-out out
                        (if keepdims
                            (loop for d in shape for i below rank
                                  collect (if (or (null axes) (member i axes)) 1 d))
                            (loop for d in shape for i below rank
                                  unless (or (null axes) (member i axes)) collect d))
                        final-dtype :op-name "vt-std"))))
    (let ((variance (vt-var tensor :axis axis :keepdims keepdims :ddof ddof
                            :dtype exec-dtype)))
      (setf variance (vt-sqrt variance :dtype exec-dtype))
      (cond ((null out) variance)
            ((eq variance out) out)
            (t (vt-copy-into out variance) out)))))

;;; ------------------------------------------------------------------
;;; 累积
;;; ------------------------------------------------------------------

(defun %cumulative-result-dtype (tensor dtype)
  "累积类算子的结果 dtype：显式 DTYPE 优先，否则按提升表推导。
   累积是**会溢出**的算子（第 i 个结果是前 i 个元素的和），所以不能沿用输入
   的窄类型：

   | 输入 dtype | 结果 dtype |
   |---|---|
   | `:bool` `:int8` `:uint8` `:int16` `:uint16` `:int32` | `:int64` |
   | 其余（`:int64` / 浮点 / 复数） | 同输入 |

   `:bool` 归进窄整型一档的原因：`cumsum(bool)` 在 numpy 里是 `int64` 的
   **计数**（`[T F T T]` → `[1 1 2 3]`），不是逻辑或。若沿用 `:bool`，
   `2`/`3` 会写进 `(unsigned-byte 8)` 的布尔数组 —— 既破 0/1 不变量，
   又让 `(vt-sum (vt-cumsum b))` 变成 7 而不是 4。

   §17.10.12：这张表原先只写在 `%VT-CUMULATIVE` 里，`nancumsum`/`nancumprod`
   走了另一条内核（`%E3-CUMULATIVE-SKIP-NAN`）自带一份
   `(or dtype (vt-dtype input))`，于是同一族里 `cumsum` 提升、
   `nancumsum` 不提升 —— `(nancumsum int8 #(100 100))` 静默回绕成 -56。"
  (or dtype
      (case (vt-dtype tensor)
        ((:bool :int8 :uint8 :int16 :uint16 :int32) :int64)
        (t (vt-dtype tensor)))))

(defun %vt-cumulative (tensor op init-val &key axis dtype out)
  "VT-CUMULATIVE 的内核（不含浮点陷阱屏蔽）；语义与契约见下方的公开入口。"
  ;; 别名保护（§4.3 H6）：累积是**流式**读写 —— 读到第 i 个就写第 i 个位置。
  ;; 当 out 与输入在物理区间上重叠（如 out = base[1:7]、in = base[0:6]）时，
  ;; 先写的输出会污染后面还没读到的输入，实测 `(vt-cumsum in :out out)`
  ;; 得到 1,2,4,8,16,32 这种「越滚越大」的错值。这里统一走 vt-out-snapshot，
  ;; 与 vt-map / SIMD matmul 的口径一致（§16.35.3）。
  (let* ((tensor (if out (first (vt-out-snapshot out (list tensor))) tensor))
         (shape (vt-shape tensor))
         (rank (length shape))
         ;; 结果 dtype 由「输入 dtype + 显式 :dtype」决定，不由 out 决定。
         ;; v0.4.x 修复：numpy cumsum/cumprod 对精度低于平台整型的整型
         ;; 输入提升为 int64（np.cumsum(int8) → int64），原实现保持 int8
         ;; 导致 100+100 溢出回绕为 -56。提升表见 %CUMULATIVE-RESULT-DTYPE
         ;; （与 %op-out-dtype 的 sum/prod 一致）。
         (final-dtype (%cumulative-result-dtype tensor dtype))
         (lisp-type (vt-dtype->lisp-type final-dtype))
         ;; 结果形状（逻辑契约）：numpy 在 axis=None 时先展平再累积。
         ;; 原实现沿用输入形状，且 axis=nil 的递归遍历在 rank>=2 上直接
         ;; 信号 "The value NIL is not of type NUMBER"（实测原版
         ;; (vt-cumsum 2x2) 必崩）。按 CONVENTIONS §0「与 NumPy 冲突以
         ;; NumPy 为准」改为展平形状，并去掉该递归。
         (res-shape (if axis shape (list (vt-size tensor))))
         ;; 归一化后的轴（nil 表示展平）。提前算：快路径与通用路径共用，
         ;; 也保证「轴越界/重复」在每个路径上都是同一个错误时机。
         (ax (when axis (vt-normalize-axis axis rank)))
         ;; out 给出时统一入口校验（形状/dtype 严格相等/可写性）
         (result (if out
                     (vt-check-out out res-shape final-dtype :op-name "vt-cumulative")
                     (vt-zeros res-shape :dtype final-dtype)))
         (in-data (vt-data tensor)) (out-data (vt-data result))
         (in-strides (vt-strides tensor)) (in-offset (vt-offset tensor))
         (out-strides (vt-strides result)) (out-offset (vt-offset result)))
    ;; ================================================================
    ;; 快路径（类型声明驱动）：op 是内建 +/* 且输入/结果的**元素类型相同**
    ;; 且该类型属于四种物理存储类型。
    ;;
    ;; 通用路径是「逐元素 funcall op + 逐元素 vt-cast」，实测 1M 元素沿轴
    ;; 需 196ms（约 196ns/元素，比 numpy 慢 59 倍），瓶颈全部来自没有类型
    ;; 信息：
    ;;   · aref 对未声明元素类型的数组走泛型分派（慢 ~20x）
    ;;   · (funcall op ...) 每次调用都要装箱
    ;;   · (vt-cast cum final-dtype) 走 ecase + 泛型算术
    ;; 这里把「数组元素类型」与「累加器类型」同时声明，并把 op 提到循环外
    ;; 做一次 eq 分派，让 +/* 直接编译成机器指令。
    ;;
    ;; 关键：**平面与沿轴共用同一个 RUN**（区别只在步长 1 与 stride）。
    ;; 只给 axis=nil 特化、不管沿轴，会让同一个函数在
    ;; `(vt-cumsum a)` 与 `(vt-cumsum a :axis 0)` 上差两个数量级（实测 196×）。
    ;; 结果与通用路径逐位相同（同为顺序累加，铁律 1/2）。
    ;; ================================================================
    (macrolet ((cum-typed (lt)
                 ;; 存储表达式按元素类型在**编译期**选定：整数用 dtype.lisp 中
                 ;; 已声明返回类型的 %coerce-* 做回绕收窄，浮点直接存。
                 (let ((store (cond ((equal lt '(signed-byte 64)) `(%coerce-int64 acc))
                                    ((equal lt '(signed-byte 32)) `(%coerce-int32 acc))
                                    (t 'acc))))
                   `(labels ((run (sp dp cnt istep ostep)
                             ;; 从 SP 起沿 ISTEP 走 CNT 个，写到 DP 起沿 OSTEP。
                             ;; 首元素**直接拷贝**，从第二个起才做 OP：
                             ;; numpy 的 accumulate 就是这个语义（§16.30.3）——
                             ;;   np.cumsum([-0.0]) => [-0.]  而 0.0 + (-0.0) = +0.0
                             ;; 「从单位元起算」会静默洗掉 -0.0 的符号位，
                             ;; cumprod 还会在 inf 首元素上凭空造出 0*inf。
                             (declare (type fixnum sp dp cnt istep ostep)
                                      (optimize (speed 3) (safety 1)))
                             (let ((src (the (simple-array ,lt (*)) in-data))
                                   (dst (the (simple-array ,lt (*)) out-data)))
                               (declare (type (simple-array ,lt (*)) src dst))
                               (when (plusp cnt)
                                 (let ((acc (the ,lt (aref src sp))))
                                   (declare (type ,lt acc))
                                   (setf (aref dst dp) acc)
                                   (if (eq op #'+)
                                       (loop for si of-type fixnum = (+ sp istep) then (+ si istep)
                                             for di of-type fixnum = (+ dp ostep) then (+ di ostep)
                                             for i of-type fixnum from 1 below cnt
                                             do (setf acc (+ acc (aref src si)))
                                                (setf (aref dst di) ,store))
                                       (loop for si of-type fixnum = (+ sp istep) then (+ si istep)
                                             for di of-type fixnum = (+ dp ostep) then (+ di ostep)
                                             for i of-type fixnum from 1 below cnt
                                             do (setf acc (* acc (aref src si)))
                                                (setf (aref dst di) ,store)))))))
                           (run-flat ()
                             ;; 展平：整块一次顺序扫描（已保证输入/结果连续）
                             (run in-offset out-offset (vt-size result) 1 1))
                           (run-axis ()
                             ;; 沿轴：除 AX 外各维做里程计，每条 fiber 只算一次
                             ;; 起点；内层整段交给 RUN（步长 = 该轴 stride，可为负）。
                             ;;
                             ;; 「总元素数为 0」必须在这里整体跳过：下面的里程计是
                             ;; do-while 结构（先跑 body 再判断进位），shape 里只要有
                             ;; 一个 0 维，它仍会先跑一轮，于是 (aref src sp) 落在
                             ;; 长度 0 的 buffer 上 —— 实测 (vt-cumsum (vt-zeros
                             ;; '(0 3)) :axis 1) 报 "Invalid index 0 for
                             ;; (SIMPLE-ARRAY DOUBLE-FLOAT (0))"，而 numpy 正常返回
                             ;; 同形状空数组（无 fiber 可跑）。
                             (when (plusp (vt-size result))
                               (let ((dim (the fixnum (nth ax shape)))
                                     (istep (the fixnum (nth ax in-strides)))
                                     (ostep (the fixnum (nth ax out-strides)))
                                     (idx (make-array (max 1 rank)
                                                      :element-type 'fixnum
                                                      :initial-element 0)))
                                 (declare (type (simple-array fixnum (*)) idx))
                                 (loop
                                   (let ((sp in-offset) (dp out-offset))
                                     (dotimes (d rank)
                                       (unless (= d ax)
                                         (incf sp (* (aref idx d) (nth d in-strides)))
                                         (incf dp (* (aref idx d) (nth d out-strides)))))
                                     (run sp dp dim istep ostep))
                                   ;; 里程计：跳过 AX 维，逐位向左进位
                                   (let ((carry t))
                                     (loop for d of-type fixnum from (1- rank) downto 0
                                           while carry
                                           do (unless (= d ax)
                                                (incf (aref idx d))
                                                (if (< (aref idx d) (nth d shape))
                                                    (setf carry nil)
                                                    (setf (aref idx d) 0))))
                                     (when carry (return))))))))
                     (if ax (run-axis) (run-flat))))))
      (when (and (member op (list #'+ #'*))
                 (equal (array-element-type in-data)
                        (array-element-type out-data))
                 (member (array-element-type in-data)
                         (list 'double-float 'single-float
                               '(signed-byte 64) '(signed-byte 32))
                         :test #'equal)
                 ;; axis=nil 时要求全连续（展平后才是行主序）；沿轴时
                 ;; 走 strides，任意布局都成立，无需连续。
                 (or ax
                     (and (vt-contiguous-p tensor)
                          (vt-contiguous-p result))))
        (let ((et (array-element-type in-data)))
          (cond ((equal et 'double-float)     (cum-typed double-float))
                ((equal et 'single-float)     (cum-typed single-float))
                ((equal et '(signed-byte 64)) (cum-typed (signed-byte 64)))
                ((equal et '(signed-byte 32)) (cum-typed (signed-byte 32)))
                (t nil)))
        (return-from %vt-cumulative result)))
    (if ax
        ;; ---------------- 沿指定轴累积（形状不变）----------------
        ;; 通用回退路径：dtype 不在四种存储类型内、或输入/结果元素类型不同
        ;; （如 int8→int64 提升、显式 :dtype 改变宽度）。语义正确但慢
        ;; （逐元素 funcall + vt-cast），正常情况都被上面的特化路径接走。
        ;;
        ;; 与快路径同一条空数组问题：ADVANCE 是「先跑 body 再进位」的结构，
        ;; 元素数为 0 时仍会跑一轮 body —— ax-dim > 0 而**其他**维为 0
        ;; （如 (0,3) 沿 axis 1）就走 (aref in-data 0)。整段跳过。
        (when (plusp (vt-size result))
          (let* ((ax-dim (nth ax shape))
                 (indices (make-array rank :element-type '(signed-byte 64)
                                           :initial-element 0)))
            (labels ((advance ()
                       (loop for d from (1- rank) downto 0
                             when (/= d ax)
                               do (incf (aref indices d))
                                  (if (< (aref indices d) (nth d shape))
                                      (return-from advance t)
                                      (setf (aref indices d) 0)))))
              (loop
                (let ((in-ptr in-offset) (out-ptr out-offset))
                  (loop for d from 0 below rank do
                    (incf in-ptr (* (aref indices d)
                                    (nth d in-strides)))
                    (incf out-ptr (* (aref indices d)
                                     (nth d out-strides))))
                  (let ((in-stride (nth ax in-strides))
                        (out-stride (nth ax out-strides))
                        (cum (coerce init-val lisp-type)))
                    ;; 首元素直拷（numpy accumulate 语义，§16.30.3）：
                    ;; 每条 fiber 的第一个输出 = 输入本身，不是 OP(单位元, 输入)。
                    (when (plusp ax-dim)
                      (let ((v (aref in-data in-ptr)))
                        (setf cum v)
                        (setf (aref out-data out-ptr) (vt-cast v final-dtype))))
                    (loop for i from 1 below ax-dim do
                      (setf cum (funcall op cum (aref in-data (+ in-ptr (* i in-stride)))))
                      (setf (aref out-data (+ out-ptr (* i out-stride)))
                            (vt-cast cum final-dtype)))))
                (unless (advance) (return))))))
        ;; ---------------- 全局累积（axis=nil）：展平后线性累加 ----------------
        ;; 原实现是「递归遍历 + funcall op + 逐元素 vt-cast」：rank>=2 时
        ;; 直接崩，且 1M 元素耗时 227ms。此处改为对展平视图的一次线性扫描，
        ;; 语义与 numpy 的 flat 累积一致；非常规 dtype 仍走通用 funcall/cast
        ;; 兜底（结果正确，仅慢）。
        (let* ((flat (vt-ravel tensor))
               (src (vt-data flat))
               (soff (the fixnum (vt-offset flat)))
               (dst (vt-data result))
               (n (the fixnum (vt-size result)))
               (doff (the fixnum (vt-offset result)))
               (conv (vt-cast-fun final-dtype))
               (cum (coerce init-val lisp-type)))
          (declare (type fixnum soff n doff))
          ;; 首元素直拷：cumsum([-0.0]) 必须是 -0.0（numpy 实测），
          ;; 而 0.0 + (-0.0) = +0.0 会把符号位洗掉。§16.30.3
          (when (plusp n)
            (let ((v (aref src soff)))
              (setf cum v)
              (setf (aref dst doff) (funcall conv v))))
          (loop for i of-type fixnum from 1 below n
                do (setf cum (funcall op cum (aref src (+ soff i))))
                   (setf (aref dst (+ doff i)) (funcall conv cum)))))
    result))

(defun vt-cumulative (tensor op init-val &key axis dtype out)
  "累积归约核心原语：沿 AXIS 依次累积 OP（#\+ / #\*），以 INIT-VAL 起始。
  dtype 语义（§4.2 H3）：结果 dtype = 显式 :dtype，否则为输入 dtype；out 必须精确匹配。

  结果形状（v0.4.1 逻辑修复，对标 numpy）：
    axis=NIL → **先展平再累积**，返回一维（np.cumsum([[1,2],[3,4]]) -> (4,)）；
    axis 给定 → 形状与输入相同，仅该轴被累积。

  首元素直拷（§16.30.3）：numpy 的 accumulate 不是「从单位元起算」，
  首个输出等于输入本身 —— `np.cumsum([-0.0])` 给 `-0.0`，而 `0.0 + (-0.0)` 给
  `+0.0`。符号零是语义信息（`1/x` → ∓Inf、`log` 的分支切割），不能静默洗掉。

  NaN/Inf（§5.5 / §7）：外壳把内核包在 WITH-FLOAT-SAFE 里。SBCL 默认四类浮点
  陷阱全开，`inf + (-inf)`、`inf * 0` 会直接抛 FLOATING-POINT-INVALID-OPERATION，
  而 numpy 只是给出 nan 并继续（`np.cumprod([inf, 0])` → `[inf, nan]`）。
  用「外壳 + 内核」两层而不是把 150 行循环体整体缩进，是为了让 diff 只反映语义变更。"
  (setf tensor (ensure-vt tensor))
  (with-float-safe
   (%vt-cumulative tensor op init-val :axis axis :dtype dtype :out out)))

(defun vt-cumsum (tensor &key axis dtype out)
  "沿 AXIS 的累积和（axis 缺省全展平）。等价 (vt-cumulative tensor #\+ 0 :axis axis)。"
  (setf tensor (ensure-vt tensor))
  (when (%cx-any-p tensor)
    (return-from vt-cumsum (%cx-op-cumsum tensor :axis axis :dtype dtype :out out)))
  (vt-cumulative tensor #'+ 0 :axis axis :dtype dtype :out out))

(defun vt-cumprod (tensor &key axis dtype out)
  "沿 AXIS 的累积积（axis 缺省全展平）。等价 (vt-cumulative tensor #\* 1 :axis axis)。"
  (setf tensor (ensure-vt tensor))
  (when (%cx-any-p tensor)
    (return-from vt-cumprod (%cx-op-cumprod tensor :axis axis :dtype dtype :out out)))
  (vt-cumulative tensor #'* 1 :axis axis :dtype dtype :out out))

;;; ------------------------------------------------------------------
;;; 中位数 / 百分位 / 直方图
;;; ------------------------------------------------------------------
;;; ------------------------------------------------------------------
;;; 连续 fiber 的原地升序排序内核（vt-sort / vt-median / vt-percentile 共用）
;;; 定义位置提前到 vt-median 之前，避免调用方前向引用产生编译告警。
;;; ------------------------------------------------------------------
;;; ------------------------------------------------------------------
;;; 连续 fiber 的原地升序排序（vt-sort 快路径的引擎）
;;;
;;; 为什么单独写引擎：通用路径把每个 fiber 摊成 **list** 再 stable-sort，
;;; 1M 元素要 cons 1M 个 cell、再做指针追逐式归并 —— 实测 520ms
;;; （numpy.sort 5.5ms）。而 SBCL 通用 SORT 作用在 specialized-array 上
;;; 反而更慢（1057ms，因为它走泛型序列协议）。所以这里按元素类型各生成
;;; 一份「数组 + 下标」的内核：
;;;   · 长度 ≤ 32 → 插入排序（小 fiber 免去 scratch 开销，典型场景是
;;;     vt-median / vt-sort 沿轴排序长度几十的 fiber）
;;;   · 更长 → 自底向上稳定归并（顺序访存、无 cons）
;;; 语义与通用路径逐位一致：升序；NaN 统一排在各 fiber 末尾，且保持
;;; 原有相对顺序（稳定压缩 + 尾部回填）。铁律 1/2 不变。
;;; ------------------------------------------------------------------
;;; ------------------------------------------------------------------
;;; 连续 fiber 的原地升序排序（vt-sort 快路径 / vt-median / vt-percentile /
;;; vt-unique / vt-argsort 共用的引擎）
;;;
;;; 三层结构（铁律 1/2：连续性只影响选路，不影响结果）：
;;;   · 长度 ≤ 32            → 插入排序（小 fiber 免去 scratch 开销）
;;;   · 33 … +RADIX-MIN+-1   → 自底向上稳定归并（顺序访存、零 cons）
;;;   · ≥ +RADIX-MIN+        → LSD 基数排序（稳定、O(n)、无最坏情况）
;;; 语义与通用路径逐位一致：升序；NaN 统一排在各 fiber 末尾，且保持
;;; 原有相对顺序（稳定压缩 + 尾部回填）。铁律 1/2 不变。
;;;
;;; 为什么加基数排序：1M double 的稳定归并约 30ms（numpy 5.5ms），而基数
;;; 排序每遍只做「计数 + 前缀和 + 散射」，没有比较分支；16-bit 桶对
;;; double 是 4 遍，对 float32/int32 是 2 遍。窄整型（8/16 位）原来直接
;;; 落回通用 list 路径（1M int8 实测 113ms），现在走 8-bit 桶的计数排序
;;; （1M 约 1.5ms）。
;;;
;;; 键的构造（全部在 fixnum 上完成，避免 64-bit 装箱）：
;;;   · 有符号整数：符号位翻转（v xor 2^(n-1)），无符号序 = 数值序；
;;;   · 浮点：IEEE-754 位模式变可比较整数（符号位 0 → 置 1；符号位 1 →
;;;     按位取反），±0 统一到同一键（稳定排序因此保持 ±0 的原相对顺序，
;;;     与 `<` 比较语义一致）；NaN 已由调用方稳定压到 fiber 尾部，不进内核；
;;;   · 64 位类型拆成 hi/lo 两个 32-bit fixnum 键，按 16-bit 数字 4 遍。
;;; ------------------------------------------------------------------

(defconstant +radix-min+ 4096
  "32/64 位类型启用基数排序的最小 fiber 长度。
   16-bit 桶计数表（65536 项 fixnum，512KB）的清零成本要摊到足够多的
   元素上才划算；更短的 fiber 仍走自底向上稳定归并。8/16 位窄整型只用
   256 桶，从长度 33 起就走基数路径。")

(macrolet
    ((def-radix32 (name lt keyf passes buckets dshift)
       `(defun ,name (data base n aux cnt)
          "单键 LSD 基数排序：DATA[BASE, BASE+N) 升序（稳定），结果写回 DATA。
           AUX 为长度 ≥ N 的等长 scratch，CNT 为 BUCKETS 项 fixnum 计数表
           （均由调用方复用，避免每 fiber 重新分配）。"
          (declare (optimize (speed 3) (safety 1) (debug 0))
                   (type (simple-array ,lt (*)) data aux)
                   (type (simple-array fixnum (,buckets)) cnt)
                   (type fixnum base n))
          (if (<= n 32)
              ;; ---- 插入排序（小 fiber）----
              (dotimes (ii (1- n))
                (let* ((i (the fixnum (+ base ii 1)))
                       (x (aref data i))
                       (j (the fixnum (+ base ii))))
                  (declare (type fixnum i j))
                  (loop while (and (>= j base) (< x (aref data j))) do
                    (setf (aref data (1+ j)) (aref data j))
                    (decf j))
                  (setf (aref data (1+ j)) x)))
              ;; ---- LSD 基数排序：每遍一次「计数 → 前缀和 → 散射」----
              (let ((src data) (dst aux) (soff base) (doff 0))
                (declare (type (simple-array ,lt (*)) src dst)
                         (type fixnum soff doff))
                (dotimes (pass ,passes)
                  (let ((shift (the fixnum (* pass ,dshift))))
                    (declare (type fixnum shift))
                    (fill cnt 0)
                    (dotimes (i n)
                      (declare (type fixnum i))
                      (let* ((v (aref src (the fixnum (+ soff i))))
                             (d (the fixnum
                                     (logand (ash ,keyf
                                                  (the fixnum (- shift)))
                                             ,(1- buckets)))))
                        (declare (type fixnum d))
                        (incf (aref cnt d))))
                    (let ((s 0))
                      (declare (type fixnum s))
                      (dotimes (b ,buckets)
                        (declare (type fixnum b))
                        (let ((c (aref cnt b)))
                          (declare (type fixnum c))
                          (setf (aref cnt b) s)
                          (incf s c))))
                    (dotimes (i n)
                      (declare (type fixnum i))
                      (let* ((v (aref src (the fixnum (+ soff i))))
                             (d (the fixnum
                                     (logand (ash ,keyf
                                                  (the fixnum (- shift)))
                                             ,(1- buckets))))
                             (p (aref cnt d)))
                        (declare (type fixnum d p))
                        (setf (aref dst (the fixnum (+ doff p))) v)
                        (setf (aref cnt d) (the fixnum (1+ p))))))
                  (rotatef src dst)
                  (rotatef soff doff))
                (unless (eq src data)
                  (replace data src :start1 base :end1 (+ base n)
                                 :start2 0 :end2 n))))))
     (def-radix64 (name lt khi klo)
       `(defun ,name (data base n aux cnt)
          "双键 LSD 基数排序（hi/lo 各 32 位、16-bit 数字共 4 遍）：
           DATA[BASE, BASE+N) 升序（稳定），结果写回 DATA。
           AUX 为长度 ≥ N 的等长 scratch，CNT 为 65536 项 fixnum 计数表。"
          (declare (optimize (speed 3) (safety 1) (debug 0))
                   (type (simple-array ,lt (*)) data aux)
                   (type (simple-array fixnum (65536)) cnt)
                   (type fixnum base n))
          (if (<= n 32)
              (dotimes (ii (1- n))
                (let* ((i (the fixnum (+ base ii 1)))
                       (x (aref data i))
                       (j (the fixnum (+ base ii))))
                  (declare (type fixnum i j))
                  (loop while (and (>= j base) (< x (aref data j))) do
                    (setf (aref data (1+ j)) (aref data j))
                    (decf j))
                  (setf (aref data (1+ j)) x)))
              (let ((src data) (dst aux) (soff base) (doff 0))
                (declare (type (simple-array ,lt (*)) src dst)
                         (type fixnum soff doff))
                (dotimes (pass 4)
                  (let* ((use-lo (< pass 2))
                         ;; 每对 pass 内：偶数遍取低 16 位、奇数遍取高 16 位
                         ;; （lo 两遍 → hi 两遍），4 遍覆盖 64-bit 键的全部位。
                         (shift (the fixnum (if (evenp pass) 0 16))))
                    (declare (type fixnum shift))
                    (fill cnt 0)
                    (dotimes (i n)
                      (declare (type fixnum i))
                      (let* ((v (aref src (the fixnum (+ soff i))))
                             (kk (the fixnum (if use-lo ,klo ,khi)))
                             (d (the fixnum (logand (ash kk (the fixnum (- shift)))
                                                    #xffff))))
                        (declare (type fixnum d))
                        (incf (aref cnt d))))
                    (let ((s 0))
                      (declare (type fixnum s))
                      (dotimes (b 65536)
                        (declare (type fixnum b))
                        (let ((c (aref cnt b)))
                          (declare (type fixnum c))
                          (setf (aref cnt b) s)
                          (incf s c))))
                    (dotimes (i n)
                      (declare (type fixnum i))
                      (let* ((v (aref src (the fixnum (+ soff i))))
                             (kk (the fixnum (if use-lo ,klo ,khi)))
                             (d (the fixnum (logand (ash kk (the fixnum (- shift)))
                                                    #xffff)))
                             (p (aref cnt d)))
                        (declare (type fixnum d p))
                        (setf (aref dst (the fixnum (+ doff p))) v)
                        (setf (aref cnt d) (the fixnum (1+ p))))))
                  (rotatef src dst)
                  (rotatef soff doff))
                (unless (eq src data)
                  (replace data src :start1 base :end1 (+ base n)
                                 :start2 0 :end2 n)))))))
  ;; 8/16 位窄整型：8-bit 桶（256 项），1~2 遍
  (def-radix32 %radix-u8  (unsigned-byte 8)  (logand v 255) 1 256 8)
  (def-radix32 %radix-i8  (signed-byte 8)    (logxor (logand v 255) 128) 1 256 8)
  (def-radix32 %radix-u16 (unsigned-byte 16) (logand v 65535) 2 256 8)
  (def-radix32 %radix-i16 (signed-byte 16)   (logxor (logand v 65535) 32768) 2 256 8)
  ;; 32 位：16-bit 桶，2 遍
  (def-radix32 %radix-i32 (signed-byte 32)
    (logxor (logand v #xffffffff) #x80000000) 2 65536 16)
  (def-radix32 %radix-sf single-float
    (let ((b (sb-kernel:single-float-bits v)))
      (cond ((zerop v) #x80000000)
            ((< b 0) (logxor (logand b #xffffffff) #xffffffff))
            (t (logxor b #x80000000)))) 2 65536 16)
  ;; 64 位：hi/lo 双键，4 遍
  (def-radix64 %radix-i64 (signed-byte 64)
    (logxor (logand (ash v -32) #xffffffff) #x80000000)
    (logand v #xffffffff))
  (def-radix64 %radix-df double-float
    (let ((b (sb-kernel:double-float-high-bits v)))
      (if (zerop v) #x80000000
          (if (< b 0) (logxor (logand b #xffffffff) #xffffffff)
              (logxor b #x80000000))))
    (let ((b (sb-kernel:double-float-high-bits v))
          (l (sb-kernel:double-float-low-bits v)))
      (if (zerop v) 0
          (if (< b 0) (logxor l #xffffffff) l)))))

(macrolet ((def-sorters (sorter msort lt floatp radix-fn buckets)
             `(progn
                (defun ,msort (a b base n)
                  "对 A 的 [BASE, BASE+N) 段做自底向上稳定归并，结果落回 A。
                   B 是等长 scratch（只用到 [0,N)）。A/B 交替承担源与目标，
                   故每轮只有「一读一写」，而旧实现是「写 AUX + 整段 REPLACE
                   回 V」—— 同样一趟归并要碰两遍内存。"
                  (declare (optimize (speed 3) (safety 1) (debug 0))
                           (type (simple-array ,lt (*)) a b)
                           (type fixnum base n))
                  (let ((w 1) (src a) (dst b) (off-s base) (off-d 0) (flip nil))
                    (declare (type fixnum w off-s off-d)
                             (type (simple-array ,lt (*)) src dst))
                    (loop while (< w n) do
                      (let ((lo 0))
                        (declare (type fixnum lo))
                        (loop while (< lo n) do
                          (let* ((mid (min (+ lo w) n))
                                 (hi (min (+ lo w w) n))
                                 (i lo) (j mid) (k lo))
                            (declare (type fixnum mid hi i j k))
                            (loop while (and (< i mid) (< j hi)) do
                              (if (< (aref src (+ off-s j)) (aref src (+ off-s i)))
                                  (progn (setf (aref dst (+ off-d k))
                                               (aref src (+ off-s j)))
                                         (incf j))
                                  (progn (setf (aref dst (+ off-d k))
                                               (aref src (+ off-s i)))
                                         (incf i)))
                              (incf k))
                            (loop while (< i mid) do
                              (setf (aref dst (+ off-d k)) (aref src (+ off-s i)))
                              (incf i) (incf k))
                            (loop while (< j hi) do
                              (setf (aref dst (+ off-d k)) (aref src (+ off-s j)))
                              (incf j) (incf k)))
                          (incf lo (* 2 w))))
                      (rotatef src dst) (rotatef off-s off-d)
                      (setf flip (not flip))
                      (setf w (* 2 w)))
                    ;; 轮数为奇数时最后一趟写在 scratch 上，要搬回 A。
                    (when flip
                      (replace a src :start1 base :end1 (+ base n)
                                     :start2 0 :end2 n))))
                (defun ,sorter (data n count)
                  "把 DATA 中 COUNT 段、每段长度 N 的连续 fiber 各自原地升序排序。"
                  (declare (optimize (speed 3) (safety 1) (debug 0))
                           (type (simple-array ,lt (*)) data)
                           (type fixnum n count))
                  (with-float-safe
                    (let ((aux (make-array (max n 1) :element-type ',lt))
                          (cnt nil)
                          ,@(when floatp
                              `((nanv (make-array (max n 1) :element-type ',lt)))))
                      (declare (type (simple-array ,lt (*)) aux)
                               (type (or null (simple-array fixnum (,buckets))) cnt))
                      (dotimes (c count)
                        (let* ((base (* c n))
                               (k n)
                               ,@(when floatp `((m 0))))
                          (declare (type fixnum base k))
                          ,@(when floatp
                              `((declare (type fixnum m))
                                ;; 先扫描是否存在 NaN：常见无 NaN 输入只读一遍就进内核，
                                ;; 省掉稳定压缩整段的写回（含非 NaN 前移与尾部回填）。
                                (let ((has-nan nil))
                                  (dotimes (i n)
                                    (declare (type fixnum i))
                                    (let ((x (aref data (+ base i))))
                                      (when (not (= x x))
                                        (setf has-nan t)
                                        (return))))
                                  (if has-nan
                                      ;; 稳定压缩：非 NaN 依次前移，NaN 收集备用
                                      (let ((w 0))
                                        (declare (type fixnum w))
                                        (dotimes (i n)
                                          (let ((x (aref data (+ base i))))
                                            (if (not (= x x))
                                                (progn (setf (aref nanv m) x) (incf m))
                                                (progn (setf (aref data (+ base w)) x)
                                                       (incf w)))))
                                        (setf k w))
                                      (setf k n)))))
                          (when (> k 1)
                            (cond
                              ;; ---- 插入排序（小 fiber）----
                              ((<= k 32)
                               (dotimes (ii (1- k))
                                 (let* ((i (1+ ii))
                                        (x (aref data (+ base i)))
                                        (j (1- i)))
                                   (declare (type fixnum i j))
                                   (loop while (and (>= j 0)
                                                    (< x (aref data (+ base j)))) do
                                     (setf (aref data (+ base (1+ j))) (aref data (+ base j)))
                                     (decf j))
                                   (setf (aref data (+ base (1+ j))) x))))
                              ;; ---- 基数排序（大 fiber；计数表按需分配一次复用）----
                              ((>= k +radix-min+)
                               (unless cnt
                                 (setf cnt (make-array ,buckets :element-type 'fixnum)))
                               (,radix-fn data base k aux cnt))
                              ;; ---- 稳定归并（中等 fiber）----
                              (t (,msort data aux base k))))
                          ,@(when floatp
                              `((dotimes (i m)
                                  (setf (aref data (+ base k i)) (aref nanv i)))))))))))))
  (def-sorters %sort-fibers-df %msort-df double-float t %radix-df 65536)
  (def-sorters %sort-fibers-sf %msort-sf single-float t %radix-sf 65536)
  (def-sorters %sort-fibers-i64 %msort-i64 (signed-byte 64) nil %radix-i64 65536)
  (def-sorters %sort-fibers-i32 %msort-i32 (signed-byte 32) nil %radix-i32 65536))

;; 8/16 位窄整型：无归并路径（256 桶的计数/基数排序从长度 33 起就划算）。
(macrolet ((def-count-sorter (sorter lt radix-fn)
             `(defun ,sorter (data n count)
                "把 DATA 中 COUNT 段、每段长度 N 的连续 fiber 各自原地升序排序。"
                (declare (optimize (speed 3) (safety 1) (debug 0))
                         (type (simple-array ,lt (*)) data)
                         (type fixnum n count))
                (let ((aux (make-array (max n 1) :element-type ',lt))
                      (cnt (make-array 256 :element-type 'fixnum)))
                  (declare (type (simple-array ,lt (*)) aux)
                           (type (simple-array fixnum (256)) cnt))
                  (dotimes (c count)
                    (let ((base (the fixnum (* c n))))
                      (unless (<= n 1)
                        (,radix-fn data base n aux cnt))))))))
  (def-count-sorter %sort-fibers-u8 (unsigned-byte 8) %radix-u8)
  (def-count-sorter %sort-fibers-i8 (signed-byte 8) %radix-i8)
  (def-count-sorter %sort-fibers-u16 (unsigned-byte 16) %radix-u16)
  (def-count-sorter %sort-fibers-i16 (signed-byte 16) %radix-i16))

(defun %sort-fibers (data n count)
  "按 DATA 的实际元素类型分派到对应的 fiber 排序内核；其余类型返回 NIL
   （调用方据此回退通用 list 路径，铁律 2）。"
  (declare (type fixnum n count))
  (let ((et (array-element-type data)))
    (cond ((equal et 'double-float)     (%sort-fibers-df data n count) t)
          ((equal et 'single-float)     (%sort-fibers-sf data n count) t)
          ((equal et '(signed-byte 64)) (%sort-fibers-i64 data n count) t)
          ((equal et '(signed-byte 32)) (%sort-fibers-i32 data n count) t)
          ((equal et '(signed-byte 16)) (%sort-fibers-i16 data n count) t)
          ((equal et '(unsigned-byte 16)) (%sort-fibers-u16 data n count) t)
          ((equal et '(signed-byte 8))  (%sort-fibers-i8 data n count) t)
          ;; :bool 与 :uint8 共用 (unsigned-byte 8) 物理存储（§17.1）
          ((equal et '(unsigned-byte 8)) (%sort-fibers-u8 data n count) t)
          (t nil))))


;;; 顺序统计量的公共取数层（median / percentile / quantile / nanmedian 共用）
;;;
;;; v0.4.3 性能修复：这四个函数原来统一
;;;     (loop for i below n collect (aref data i))   → list
;;;     (vt-numpy-sort list #'<)
;;; 而 vt-numpy-sort 内部又 (coerce sequence 'list)，然后按 NaN 拆两个 list、
;;; append、stable-sort —— 1M 元素要 cons 两遍、再做指针追逐式归并。
;;; 实测 median 773ms / percentile 709ms / nanmedian 644ms
;;; （numpy 分别 10.0ms / 12.3ms / 10.2ms，差 60–77 倍）。
;;;
;;; 改用「专用数组 + %sort-fibers」：一次 replace + 原地稳定归并，零 cons，
;;; 之后按下标直接取顺序统计量。元素类型不在支持集内时仍回退 list 路径
;;; （语义完全相同）。
;;;
;;; 顺序保证：升序，NaN 稳定压到末尾 —— 因此「末尾元素是 NaN」⇔「存在
;;; NaN」，检查一个元素即可判定，无需再 O(n) 扫一遍。
;;; ------------------------------------------------------------------

(defun %sortable-element-type-p (et)
  "元素类型是否在排序内核（基数/归并/计数）支持集内。
   含 8/16 位窄整型（含 :bool / :uint8 的 (unsigned-byte 8) 物理存储）：
   此前只有 4 种，窄整型会落回通用 list 路径（1M int8 实测 113ms）。"
  (member et '(double-float single-float (signed-byte 64) (signed-byte 32)
               (signed-byte 16) (unsigned-byte 16) (signed-byte 8)
               (unsigned-byte 8))
          :test #'equal))

;;; ==================================================================
;;; 顺序统计（quickselect）——median / percentile / nanpercentile 共用
;;;
;;; 原实现为了取一个分位点，把整份数据**全排序**（1M double 约 133ms，
;;; numpy 用 introselect 只要 12–19ms）。这里补一个 O(N) 的选择内核：
;;;   1. %NAN-FREE-DOUBLE-BUFFER：一趟扫描把非 NaN 元素收进 double 数组，
;;;      同时记 NaN 个数（8 路元素类型特化）；
;;;   2. %SELECT-DOUBLE：Lomuto 分区 + 三数取中，迭代式 quickselect；
;;;   3. %PERCENT-DOUBLE-BUFFER：在未排序缓冲上按 numpy 的位置公式取分位。
;;; 语义与「排序后按下标取」等价（同多重集上的第 K 小唯一），
;;; 差别只在浮点插值的计算顺序：linear 情形与 %PERCENT-FROM-SORTED
;;; 完全相同的算式与实参类型，故结果逐位一致。
;;; ==================================================================

(defun %nan-free-double-buffer (tensor)
  "把 TENSOR 的非 NaN 元素收进 double 数组（返回 (values BUF M HAS-NAN-P)）。
   BUF 长度 = 张量元素总数，只有前 M 个有效。"
  (let* ((c (vt-contiguous (vt-flatten tensor)))
         (size (vt-size c))
         (buf (make-array size :element-type 'double-float))
         (m 0)
         (nans 0))
    (declare (type fixnum size m nans)
             (type (simple-array double-float (*)) buf))
    (macrolet ((scan (lt)
                 `(let ((d (the (simple-array ,lt (*)) (vt-data c)))
                        (off (vt-offset c)))
                    (declare (type (simple-array ,lt (*)) d)
                             (type fixnum off))
                    (dotimes (i size)
                      (declare (type fixnum i))
                      (let ((x (coerce (aref d (the fixnum (+ off i))) 'double-float)))
                        (if (/= x x)
                            (incf nans)
                            (progn (setf (aref buf m) x) (incf m))))))))
      (with-float-safe
        (let ((et (array-element-type (vt-data c))))
          (cond ((equal et 'double-float) (scan double-float))
                ((equal et 'single-float) (scan single-float))
                ((equal et '(signed-byte 64)) (scan (signed-byte 64)))
                ((equal et '(signed-byte 32)) (scan (signed-byte 32)))
                ((equal et '(signed-byte 16)) (scan (signed-byte 16)))
                ((equal et '(signed-byte 8)) (scan (signed-byte 8)))
                ((equal et '(unsigned-byte 16)) (scan (unsigned-byte 16)))
                ((equal et '(unsigned-byte 8)) (scan (unsigned-byte 8)))
                (t (dotimes (i size)
                     (declare (type fixnum i))
                     (let ((x (coerce (aref (vt-data c) (the fixnum (+ (vt-offset c) i)))
                                      'double-float)))
                       (if (/= x x)
                           (incf nans)
                           (progn (setf (aref buf m) x) (incf m))))))))))
    (values buf m (plusp nans))))

(defun %select-double (v n k)
  "返回 V[0,N) 中第 K 小（0 基）的值；V 会被就地重排。
   三分区（<, =, >）+ 三数取中，迭代实现（无递归、无额外分配）。

   两条护栏，各自对应一类**实测过**的真实输入：

   1. **必须三分区**（不能用 Lomuto 两分区）：两分区在「大量重复值」上退化
      —— 每趟只剥掉 pivot 那一个元素。400k 全等：两分区 20.3 s、三分区
      0 ms；7 个值循环：364 ms → 2 ms。三分区一趟就把等于 pivot 的整段
      [LT, GT] 剥掉，命中即返回，全等输入 O(n) 结束。

   2. **必须设访问量上限**：三分区在三数取中的坏排列上仍会退化 —— 400k
      **整体降序**且 K = N/2-1 时，每趟只削掉极窄一段：451 趟、30.2M 次
      访问、142 ms（同一数组 K = N/2 只要 1 趟 2 ms）。累计访问超过 4N 就
      改用库内归并内核 %SORT-FIBERS 排完整段再取第 K 个，把最坏情况钉在
      O(n log n)：实测该用例 142 ms → 15 ms，而常见路径只多一次 INCF/元素。"
  (declare (type (simple-array double-float (*)) v)
           (type fixnum n k))
  (labels ((swp (a b)
             (declare (type fixnum a b))
             (let ((tmp (aref v a))) (setf (aref v a) (aref v b) (aref v b) tmp))))
    (let ((lo 0)
          (hi (the fixnum (1- n)))
          (visits 0)
          (limit (the fixnum (* 4 n))))
      (declare (type fixnum lo hi visits limit))
      (loop
        (when (>= lo hi) (return (aref v lo)))
        (let ((mid (the fixnum (floor (+ lo hi) 2))))
          (declare (type fixnum mid))
          (when (> (aref v mid) (aref v hi)) (swp mid hi))
          (when (> (aref v lo) (aref v hi)) (swp lo hi))
          (when (> (aref v mid) (aref v lo)) (swp mid lo)))
        (let ((pivot (aref v lo))
              (lt lo)                 ; [lo, lt)  < pivot
              (gt hi)                 ; (gt, hi]  > pivot
              (i lo))                 ; 游标
          (declare (type fixnum lt gt i) (type double-float pivot))
          (loop
            (when (> i gt) (return))
            (incf visits)
            (cond ((< (aref v i) pivot) (swp lt i) (incf lt) (incf i))
                  ((> (aref v i) pivot) (swp i gt) (decf gt))
                  (t (incf i))))
          ;; 退化护栏：整段排序后直接取第 K 个（缓冲区仍含全部 N 个元素）
          (when (> visits limit)
            (%sort-fibers v n 1)
            (return (aref v k)))
          (cond ((< k lt) (setf hi (the fixnum (1- lt))))
                ((> k gt) (setf lo (the fixnum (1+ gt))))
                (t (return pivot))))))))

(defun %select-two-double (buf m k1 k2)
  "取序位 K1、K2 两个值（K1 ≤ K2），返回 (values V1 V2)。就地重排 BUF。

   为什么不是「两次 `%select-double`」：选完 K1 之后数组已经分区完毕，
   再对**同一个缓冲区**从 lo=0/hi=n-1 起选 K2，三数取中的中位数样本
   （v[lo]、v[mid]、v[hi]）恰好退化成「已经就位的 K1 序位值」，于是每趟
   只削掉一个元素 → 累计访问量必然冲破 4N 护栏 → 整段重排。1M 实测
   145 ms（单次 select 只要 17 ms），而 numpy 只要 10 ms。

   选完 K1 有一条现成的不变量：{buf[0..k1]} 就是最小的 K1+1 个元素
   （三区分区保证下标 < K1 的都 ≤ buf[K1]，> K1 的都 ≥ buf[K1]）。所以
   K2 = K1+1 时答案就是尾部 [K1+1, M) 的最小值 —— 一趟线性扫描，1M 约
   1 ms。分位位置 `q*(m-1)` 的 lower/upper 恰好只差 1，正好落在这条路上。"
  (declare (type (simple-array double-float (*)) buf) (type fixnum m k1 k2))
  (let ((v1 (%select-double buf m k1)))
    (values v1
            (cond ((= k2 k1) v1)
                  ((= k2 (the fixnum (1+ k1)))
                   (let ((best (aref buf (the fixnum (1+ k1)))))
                     (declare (type double-float best))
                     (loop for i fixnum from (+ k1 2) below m
                           do (let ((x (aref buf i)))
                                (declare (type double-float x))
                                (when (< x best) (setf best x))))
                     best))
                  (t (%select-double buf m k2))))))

(defun %percent-double-buffer (buf m q interpolation)
  "在未排序缓冲 BUF[0,M) 上按 numpy 位置公式取 Q 分位点（就地重排 BUF）。"
  (declare (type (simple-array double-float (*)) buf) (type fixnum m)
           (type double-float q))
  (let* ((idx (* q (1- m)))
         (lower (floor idx))
         (upper (min (ceiling idx) (1- m)))
         (frac (- idx lower)))
    (declare (type fixnum lower upper) (type double-float frac))
    (case interpolation
      (:linear (multiple-value-bind (lv hv) (%select-two-double buf m lower upper)
                 (if (= lower upper)
                     lv
                     (+ (* (- 1.0d0 frac) lv) (* frac hv)))))
      (:lower (%select-double buf m lower))
      (:higher (%select-double buf m upper))
      (:midpoint (multiple-value-bind (lv hv) (%select-two-double buf m lower upper)
                   (/ (+ lv hv) 2.0d0)))
      (:nearest (%select-double buf m (if (<= frac 0.5d0) lower upper))))))

(defun %sorted-values (tensor)
  "把 TENSOR 的全部元素升序排序（NaN 在末尾）并返回 (values SEQ N)。
   SEQ 为专用数组（快路径）或 list（兜底），二者都支持 ELT / LENGTH。"
  (let* ((c (vt-contiguous (vt-flatten tensor)))
         (n (vt-size c))
         (et (array-element-type (vt-data c))))
    (if (or (zerop n) (not (%sortable-element-type-p et)))
        (with-float-safe
          (values (if (zerop n)
                      '()
                      (vt-numpy-sort (coerce (vt-data c) 'list) #'<))
                  n))
        (let ((buf (make-array n :element-type et)))
          (replace buf (vt-data c))
          (with-float-safe (%sort-fibers buf n 1))
          (values buf n)))))

;;; ------------------------------------------------------------------
;;; 间接排序（vt-argsort 的引擎）
;;;
;;; v0.4.4 性能修复：vt-argsort 原来把每个 fiber 摊成 (cons 值 . 下标) 的
;;; **list**，再 (stable-sort list #'< :key #'car)。1M 元素 = 1M 个 cons +
;;; 指针追逐式归并，实测 146ms（numpy.argsort 19.7ms，差 7.4 倍）。
;;;
;;; 改为「值拷贝到专用数组 + 下标数组间接归并」：
;;;   · 比较走 (aref vals (aref idx j))，值数组有元素类型声明 → 标量比较；
;;;   · NaN 先用一趟 O(n) **稳定分区**挪到末尾，于是比较器里只剩一条 <
;;;     （否则每次比较都要两次 FLOATP + 两次 (not (= x x))，成本翻倍）；
;;;   · 长度 ≤ 32 用插入排序，免去 scratch 分配（沿轴 argsort 的 fiber
;;;     经常只有几十个元素）。
;;; 语义与旧实现逐位一致：升序、稳定、NaN 压下且保持原相对顺序。
;;; ------------------------------------------------------------------
(macrolet ((def-argsorter (name lt)
             `(progn
                (defun ,name (vals idx n)
                  "对 IDX[0,N) 按 VALS 升序稳定排序（间接归并，就地改 IDX）。"
                  (declare (optimize (speed 3) (safety 1) (debug 0))
                           (type (simple-array ,lt (*)) vals)
                           (type (simple-array (signed-byte 64) (*)) idx)
                           (type fixnum n))
                  (cond
                    ((<= n 1) nil)
                    ((<= n 32)
                     ;; ---- 插入排序（小 fiber）----
                     (dotimes (ii (1- n))
                       (let* ((i (1+ ii))
                              (x (aref idx i))
                              (xv (aref vals x))
                              (j (1- i)))
                         (declare (type fixnum i j) (type ,lt xv))
                         (loop while (and (>= j 0)
                                          (< xv (aref vals (aref idx j))))
                               do (setf (aref idx (1+ j)) (aref idx j))
                                  (decf j))
                         (setf (aref idx (1+ j)) x))))
                    (t
                     ;; ---- 自底向上稳定归并 ----
                     (let ((aux (make-array n :element-type '(signed-byte 64)))
                           (w 1))
                       (declare (type (simple-array (signed-byte 64) (*)) aux)
                                (type fixnum w))
                       (loop while (< w n) do
                         (let ((lo 0))
                           (declare (type fixnum lo))
                           (loop while (< lo n) do
                             (let* ((mid (min (+ lo w) n))
                                    (hi (min (+ lo w w) n))
                                    (i lo) (j mid) (k lo))
                               (declare (type fixnum mid hi i j k))
                               (loop while (and (< i mid) (< j hi)) do
                                 (if (< (aref vals (aref idx j))
                                        (aref vals (aref idx i)))
                                     (progn (setf (aref aux k) (aref idx j))
                                            (incf j))
                                     (progn (setf (aref aux k) (aref idx i))
                                            (incf i)))
                                 (incf k))
                               (loop while (< i mid) do
                                 (setf (aref aux k) (aref idx i))
                                 (incf i) (incf k))
                               (loop while (< j hi) do
                                 (setf (aref aux k) (aref idx j))
                                 (incf j) (incf k))
                               (replace idx aux :start1 lo :end1 hi
                                            :start2 lo :end2 hi))
                             (incf lo (* 2 w))))
                         (setf w (* 2 w))))))))))
  (def-argsorter %argsort-idx-df double-float)
  (def-argsorter %argsort-idx-sf single-float)
  (def-argsorter %argsort-idx-i64 (signed-byte 64))
  (def-argsorter %argsort-idx-i32 (signed-byte 32)))

;;; ------------------------------------------------------------------
;;; 间接排序（vt-argsort 的引擎）的基数排序内核
;;;
;;; 与上面的值排序同一套键构造与桶结构，只是载荷换成下标数组 IDX：
;;; 比较依据是 VALS[IDX[i]]，每遍散射时下标与键一起走，天然稳定。
;;; 语义与归并内核逐位一致：升序、稳定（同值按原下标升序）、NaN 已由
;;; %argsort-fiber 前置分区压到尾部。
;;; ------------------------------------------------------------------
(macrolet
    ((def-argsort-radix32 (name lt keyf passes buckets dshift)
       `(defun ,name (vals idx n)
          "按 VALS 对 IDX[0,N) 做 LSD 基数排序（稳定，就地）。
           先把键预计算到与下标对齐的 KEY 数组，之后每遍「键 + 下标」同步
           搬移 —— 不再每遍 `VALS[IDX[i]]` 间接访存（实测是主要瓶颈）。"
          (declare (optimize (speed 3) (safety 1) (debug 0))
                   (type (simple-array ,lt (*)) vals)
                   (type (simple-array (signed-byte 64) (*)) idx)
                   (type fixnum n))
          (let ((keys (make-array (max n 1) :element-type '(unsigned-byte 32)))
                (k2   (make-array (max n 1) :element-type '(unsigned-byte 32)))
                (aux  (make-array (max n 1) :element-type '(signed-byte 64)))
                (cnt  (make-array ,buckets :element-type 'fixnum)))
            (declare (type (simple-array (unsigned-byte 32) (*)) keys k2)
                     (type (simple-array (signed-byte 64) (*)) aux)
                     (type (simple-array fixnum (,buckets)) cnt))
            ;; 键按 IDX[i] 指向的元素取（IDX 是位置数组；NaN 前置分区会让
            ;; IDX 跳过 NaN 位置，故不能假设 IDX[i] == i）。
            (dotimes (i n)
              (declare (type fixnum i))
              (let ((v (aref vals (aref idx i))))
                (setf (aref keys i)
                      (the (unsigned-byte 32) (logand ,keyf #xffffffff)))))
            (let ((src idx) (dst aux) (sk keys) (dk k2))
              (declare (type (simple-array (signed-byte 64) (*)) src dst)
                       (type (simple-array (unsigned-byte 32) (*)) sk dk))
              (dotimes (pass ,passes)
                (let ((shift (the fixnum (* pass ,dshift))))
                  (declare (type fixnum shift))
                  (fill cnt 0)
                  (dotimes (i n)
                    (declare (type fixnum i))
                    (let ((d (the fixnum
                                  (logand (ash (aref sk i) (the fixnum (- shift)))
                                          ,(1- buckets)))))
                      (declare (type fixnum d))
                      (incf (aref cnt d))))
                  (let ((s 0))
                    (declare (type fixnum s))
                    (dotimes (b ,buckets)
                      (declare (type fixnum b))
                      (let ((c (aref cnt b)))
                        (declare (type fixnum c))
                        (setf (aref cnt b) s)
                        (incf s c))))
                  (dotimes (i n)
                    (declare (type fixnum i))
                    (let* ((k (aref sk i))
                           (d (the fixnum
                                   (logand (ash k (the fixnum (- shift)))
                                           ,(1- buckets))))
                           (p (aref cnt d)))
                      (declare (type fixnum d p))
                      (setf (aref dk p) k)
                      (setf (aref dst p) (aref src i))
                      (setf (aref cnt d) (the fixnum (1+ p))))))
                (rotatef src dst)
                (rotatef sk dk))
              (unless (eq src idx)
                (replace idx src :start1 0 :end1 n :start2 0 :end2 n))))))
     (def-argsort-radix64 (name lt khi klo)
       `(defun ,name (vals idx n)
          "按 VALS 对 IDX[0,N) 做双键 LSD 基数排序（4 遍 16-bit，稳定）。
           键拆成 hi/lo 两个 32-bit 数组，与下标三路同步搬移，避免间接访存。"
          (declare (optimize (speed 3) (safety 1) (debug 0))
                   (type (simple-array ,lt (*)) vals)
                   (type (simple-array (signed-byte 64) (*)) idx)
                   (type fixnum n))
          (let ((kh  (make-array (max n 1) :element-type '(unsigned-byte 32)))
                (kl  (make-array (max n 1) :element-type '(unsigned-byte 32)))
                (kh2 (make-array (max n 1) :element-type '(unsigned-byte 32)))
                (kl2 (make-array (max n 1) :element-type '(unsigned-byte 32)))
                (aux (make-array (max n 1) :element-type '(signed-byte 64)))
                (cnt (make-array 65536 :element-type 'fixnum)))
            (declare (type (simple-array (unsigned-byte 32) (*)) kh kl kh2 kl2)
                     (type (simple-array (signed-byte 64) (*)) aux)
                     (type (simple-array fixnum (65536)) cnt))
            (dotimes (i n)
              (declare (type fixnum i))
              (let ((v (aref vals (aref idx i))))
                (setf (aref kh i) (the (unsigned-byte 32) (logand ,khi #xffffffff)))
                (setf (aref kl i) (the (unsigned-byte 32) (logand ,klo #xffffffff)))))
            (let ((src idx) (dst aux) (sh kh) (sl kl) (dh kh2) (dl kl2))
              (declare (type (simple-array (signed-byte 64) (*)) src dst)
                       (type (simple-array (unsigned-byte 32) (*)) sh sl dh dl))
              (dotimes (pass 4)
                (let* ((use-lo (< pass 2))
                       (shift (the fixnum (if (evenp pass) 0 16)))
                       ;; 每遍只在**循环外**选定「取哪一半做数字」，避免热循环里
                       ;; 每元素一次分支（1M×4 遍的代价实测明显）。
                       (dsrc (if use-lo sl sh)))
                  (declare (type fixnum shift)
                           (type (simple-array (unsigned-byte 32) (*)) dsrc))
                  (fill cnt 0)
                  (dotimes (i n)
                    (declare (type fixnum i))
                    (let ((d (the fixnum
                                  (logand (ash (aref dsrc i) (the fixnum (- shift)))
                                          #xffff))))
                      (declare (type fixnum d))
                      (incf (aref cnt d))))
                  (let ((s 0))
                    (declare (type fixnum s))
                    (dotimes (b 65536)
                      (declare (type fixnum b))
                      (let ((c (aref cnt b)))
                        (declare (type fixnum c))
                        (setf (aref cnt b) s)
                        (incf s c))))
                  (dotimes (i n)
                    (declare (type fixnum i))
                    (let* ((d (the fixnum
                                  (logand (ash (aref dsrc i) (the fixnum (- shift)))
                                          #xffff)))
                           (p (aref cnt d)))
                      (declare (type fixnum d p))
                      (setf (aref dh p) (aref sh i))
                      (setf (aref dl p) (aref sl i))
                      (setf (aref dst p) (aref src i))
                      (setf (aref cnt d) (the fixnum (1+ p))))))
                (rotatef src dst)
                (rotatef sh dh)
                (rotatef sl dl))
              (unless (eq src idx)
                (replace idx src :start1 0 :end1 n :start2 0 :end2 n)))))))
  (def-argsort-radix32 %argsort-radix-u8 (unsigned-byte 8)
    (logand v 255) 1 256 8)
  (def-argsort-radix32 %argsort-radix-i8 (signed-byte 8)
    (logxor (logand v 255) 128) 1 256 8)
  (def-argsort-radix32 %argsort-radix-u16 (unsigned-byte 16)
    (logand v 65535) 2 256 8)
  (def-argsort-radix32 %argsort-radix-i16 (signed-byte 16)
    (logxor (logand v 65535) 32768) 2 256 8)
  (def-argsort-radix32 %argsort-radix-i32 (signed-byte 32)
    (logxor (logand v #xffffffff) #x80000000) 2 65536 16)
  (def-argsort-radix32 %argsort-radix-sf single-float
    (let ((b (sb-kernel:single-float-bits v)))
      (cond ((zerop v) #x80000000)
            ((< b 0) (logxor (logand b #xffffffff) #xffffffff))
            (t (logxor b #x80000000)))) 2 65536 16)
  (def-argsort-radix64 %argsort-radix-i64 (signed-byte 64)
    (logxor (logand (ash v -32) #xffffffff) #x80000000)
    (logand v #xffffffff))
  (def-argsort-radix64 %argsort-radix-df double-float
    (let ((b (sb-kernel:double-float-high-bits v)))
      (if (zerop v) #x80000000
          (if (< b 0) (logxor (logand b #xffffffff) #xffffffff)
              (logxor b #x80000000))))
    (let ((b (sb-kernel:double-float-high-bits v))
          (l (sb-kernel:double-float-low-bits v)))
      (if (zerop v) 0
          (if (< b 0) (logxor l #xffffffff) l)))))

(defun %argsort-dispatch (vals idx n)
  "按 VALS 的元素类型分派间接排序；不支持的类型返回 NIL。"
  (declare (type fixnum n))
  (let ((et (array-element-type vals)))
    (cond ((equal et 'double-float)
           (if (>= n +radix-min+)
               (%argsort-radix-df vals idx n)
               (%argsort-idx-df vals idx n))
           t)
          ((equal et 'single-float)
           (if (>= n +radix-min+)
               (%argsort-radix-sf vals idx n)
               (%argsort-idx-sf vals idx n))
           t)
          ((equal et '(signed-byte 64))
           (if (>= n +radix-min+)
               (%argsort-radix-i64 vals idx n)
               (%argsort-idx-i64 vals idx n))
           t)
          ((equal et '(signed-byte 32))
           (if (>= n +radix-min+)
               (%argsort-radix-i32 vals idx n)
               (%argsort-idx-i32 vals idx n))
           t)
          ((equal et '(signed-byte 16))  (%argsort-radix-i16 vals idx n) t)
          ((equal et '(unsigned-byte 16)) (%argsort-radix-u16 vals idx n) t)
          ((equal et '(signed-byte 8))   (%argsort-radix-i8 vals idx n) t)
          ((equal et '(unsigned-byte 8)) (%argsort-radix-u8 vals idx n) t)
          (t nil))))

(defun %argsort-fiber (data base stride n)
  "对 DATA 中从 BASE 起、步长 STRIDE、长度 N 的 fiber 求升序下标数组
   （int64，**相对 fiber 起点**；NaN 稳定压末尾）。
   元素类型不在支持集内时返回 NIL，调用方据此回退通用 list 路径。"
  (declare (type fixnum base stride n))
  (let ((et (array-element-type data)))
    (unless (%sortable-element-type-p et)
      (return-from %argsort-fiber nil))
    (let ((vals (make-array n :element-type et))
          (idx  (make-array n :element-type '(signed-byte 64)))
          (nans (make-array n :element-type '(signed-byte 64)))
          (m 0) (tc 0))
      (declare (type fixnum m tc))
      (with-float-safe
        (if (= stride 1)
            (replace vals data :start2 base :end2 (the fixnum (+ base n)))
            (dotimes (i n)
              (declare (type fixnum i))
              (setf (aref vals i) (aref data (the fixnum (+ base (* i stride)))))))
        ;; 稳定分区：非 NaN 保序进 IDX 前缀，NaN 下标顺序收集到 NANS
        (dotimes (i n)
          (declare (type fixnum i))
          (let ((v (aref vals i)))
            (if (and (floatp v) (%nan-p v))
                (progn (setf (aref nans tc) i) (incf tc))
                (progn (setf (aref idx m) i) (incf m)))))
        (when (> m 1)
          (%argsort-dispatch vals idx m))
        (when (plusp tc)
          (replace idx nans :start1 m :start2 0 :end2 tc)))
      idx)))

(defun %sorted-has-nan-p (seq n)
  "升序序列的末尾是 NaN ⇔ 序列中存在 NaN。"
  (and (plusp n)
       (let ((w (elt seq (1- n))))
         (and (floatp w) (%nan-p w)))))

(defun %fold-reduce-axes (tensor axes keepdims)
  "把**多个**归约轴 AXES 折成末尾一维，返回 (values 2D视图 目标形状)。

  思路：置换 (保留轴…, 归约轴…) → 重塑成 (H, D) —— H = 保留轴元素数，
  D = 归约区元素数 —— 于是「沿 (0,1) 归约」变成「沿单轴 1 归约」，
  可以直接复用测透了的单轴内核，不必再写一套多维 fiber 遍历。

  正确性前提：调用方（median / nanmedian）对归约区内元素的**顺序不敏感**
  （内部要排序），所以把归约轴搬到末尾、再把它们压成一维，不改变结果。
  `vt-reshape` 对非连续视图会自动落地（先 vt-contiguous 再重塑），
  因此任意 strides / 负步长 / 偏移的输入都成立。"
  (let* ((shape (vt-shape tensor))
         (rank (length shape))
         (axes (sort (copy-list axes) #'<))
         (kept (loop for i below rank unless (member i axes) collect i))
         (kept-shape (mapcar (lambda (i) (nth i shape)) kept))
         (red-size (reduce #'* (mapcar (lambda (i) (nth i shape)) axes)
                           :initial-value 1))
         (h (reduce #'* kept-shape :initial-value 1))
         (two (vt-reshape (vt-transpose tensor (append kept axes))
                          (list h red-size)))
         (target (if keepdims
                     (loop for d in shape for i from 0
                           collect (if (member i axes) 1 d))
                     kept-shape)))
    (values two target)))

(defun %multi-axis-reduce (fn tensor axis keepdims)
  "把 FN（一个「沿单轴归约」的张量函数）扩成多轴版本。

  做法：`%fold-reduce-axes` 折成 (H, D) → 调 (FN two :axis 1) → 重塑回目标
  形状。FN 必须是 `(fn TENSOR &key axis)` 形态的单轴归约函数。"
  (let* ((in (ensure-vt tensor))
         (axes (vt-normalize-axes axis (length (vt-shape in)))))
    (multiple-value-bind (two target)
        (%fold-reduce-axes in axes keepdims)
      (vt-reshape (funcall fn two :axis 1) target))))

(defun vt-median (tensor &key axis keepdims)
  "中位数（对标 numpy.median）。偶数个元素取中间两数平均。

   axis 接受 nil / 整数 / 整数列表。**多轴**（如 '(0 1)）与单元素列表
   （如 '(0)）都已支持：多轴先折叠成 (H, D) 再复用单轴内核（见
   %MULTI-AXIS-REDUCE），单元素列表退化成整数轴。此前 `:axis '(0 1)`
   会直接抛 `The value (0 1) is not of type ...`，而 numpy 是支持的；
   复数入参走同一折叠路径（折叠只用 transpose/reshape，与 dtype 无关）。
   :keepdims 语义同 numpy：axis=nil 时结果形状为全 1（秩不变）。"
  (setf tensor (ensure-vt tensor))
  ;; 多轴 / 单元素列表：在复数分派**之前**处理，复数也能享受折叠路径
  (when (listp axis)
    (let ((axes (vt-normalize-axes axis (length (vt-shape tensor)))))
      (cond ((null axes) (setf axis nil))
            ((null (cdr axes)) (setf axis (car axes)))
            (t (return-from vt-median
                 (%multi-axis-reduce #'vt-median tensor axes keepdims))))))
  (when (%cx-any-p tensor)
    (return-from vt-median (%cx-op-median tensor :axis axis :keepdims keepdims)))
  (with-float-safe
    (let ((nanv (vt-get-nan :float64)))
      (if axis
          ;; ---------------- 轴归约 ----------------
          (let* ((shape (vt-shape tensor))
                 (rank (length shape))
                 (ax (vt-normalize-axis axis rank))
                 (out-shape (if keepdims
                                (loop for d in shape for i from 0
                                      collect (if (= i ax) 1 d))
                                (loop for d in shape for i from 0
                                      unless (= i ax) collect d)))
                 (result (vt-zeros out-shape :dtype :float64))
                 (out-strides (vt-strides result)))
            (vt-do-each (ptr val result)
              (declare (ignore val))
              (let* ((out-idx (vt-unravel-index ptr out-shape out-strides))
                     (specs
                       (loop for i from 0 below rank
                             for out-i = (cond ((= i ax) nil)
                                               (keepdims i)
                                               ((< i ax) i)
                                               (t (1- i)))
                             collect (if (null out-i)
                                         '(:all)
                                         (list (nth out-i out-idx)))))
                     (fiber (apply #'vt-slice tensor specs))
                     (fs (vt-size fiber)))
                (setf (aref (vt-data result) ptr)
                      (if (zerop fs)
                          nanv
                          ;; v0.4.10：fiber 不再整根排序，改 quickselect。
                          ;; 1000×1000 沿轴归约 76ms → ~25ms。
                          (multiple-value-bind (buf m has-nan)
                              (%nan-free-double-buffer fiber)
                            (if (or has-nan (zerop m))
                                nanv
                                (let ((half (the fixnum (floor m 2))))
                                  (declare (type fixnum half))
                                  (if (oddp m)
                                      (%select-double buf m half)
                                      (/ (+ (%select-double buf m (1- half))
                                            (%select-double buf m half))
                                         2.0d0)))))))))
            result)
          ;; ---------------- 全局归约 ----------------
          (let* ((in-shape (vt-shape tensor))
                 (rank (length in-shape))
                 (out-shape (if keepdims
                                (make-list rank :initial-element 1)
                                nil)))
            (if (zerop (vt-size tensor))
                (make-vt out-shape nanv :dtype :float64)
                ;; v0.4.10：改用 quickselect 只取第 k 小，不再全排序 ——
                ;; 1M double 从 134ms 降到 ~20ms（numpy.median 12ms）。
                (multiple-value-bind (buf m has-nan) (%nan-free-double-buffer tensor)
                  (if has-nan
                      (make-vt out-shape nanv :dtype :float64)
                      (let ((half (the fixnum (floor m 2))))
                        (declare (type fixnum half))
                        (if (oddp m)
                            (make-vt out-shape (%select-double buf m half) :dtype :float64)
                            (make-vt out-shape
                                     (/ (+ (%select-double buf m (1- half))
                                           (%select-double buf m half))
                                        2.0d0)
                                     :dtype :float64)))))))))))

(defun %percent-from-sorted (sorted q interpolation)
  "从**已升序**的序列取 Q 分位点。SORTED 可以是专用数组（ELT = O(1)）或
   list（ELT 退化为线性，仅兜底路径）。v0.4.3：原来用 NTH，只能吃 list，
   迫使调用方把数据摊成 list —— 现统一用 ELT，可直接吃排序后的专用数组。"
  (let* ((n (length sorted))
         (idx (* q (1- n)))
         (lower (floor idx))
         (upper (min (ceiling idx) (1- n)))
         (frac (- idx lower)))
    (case interpolation
      (:linear (if (= lower upper) (vt-cast (elt sorted lower) :float64)
                   (+ (* (- 1 frac) (vt-cast (elt sorted lower) :float64))
                      (* frac (vt-cast (elt sorted upper) :float64)))))
      (:lower (vt-cast (elt sorted lower) :float64))
      (:higher (vt-cast (elt sorted upper) :float64))
      (:midpoint (/ (+ (vt-cast (elt sorted lower) :float64)
                       (vt-cast (elt sorted upper) :float64))
                    2.0d0))
      (:nearest (vt-cast (elt sorted (if (<= frac 0.5d0) lower upper)) :float64)))))

(defun vt-percentile (tensor percentile &key axis keepdims (interpolation :linear))
  "计算百分位数（对标 numpy.percentile）。
   PERCENTILE 可以是实数，也可以是**实数序列**（list / vector）：
     - 实数：结果形状同单次归约（见下）；
     - 序列：对每个分位点各算一遍，再沿**新的首轴**堆叠 —— 即结果形状为
       (分位点个数, 其余维…)，与 numpy 一致（np.percentile(a, [25,50])）。
   单个实数 PERCENTILE 必须在 [0, 100] 内：
     - 0   → 最小值
     - 50  → 中位数
     - 100 → 最大值
     越界（<0 或 >100）报错；NaN 亦报错（NaN 不满足 <= 比较）。
   INTERPOLATION 取值：:linear / :lower / :higher / :midpoint / :nearest，
     对标 numpy.percentile 的 interpolation 参数。默认 :linear。
   KEEPDIMS = t 时，轴归约保留归约轴为 1，全局归约返回 (1 1 ... 1)，
     与 numpy 的 keepdims=True 一致。
   AXIS 接受 nil / 整数 / 整数列表。**多轴**（如 '(0 1)）先经
     %FOLD-REDUCE-AXES 折叠成 (H, D) 再复用单轴内核（与 VT-MEDIAN 同一条
     路径），语义与 numpy 的轴元组一致；单元素列表退化成整数轴。
     多轴与分位点序列可以同时用：先堆叠分位点（新首轴），再折轴 —— 与
     numpy 的 np.percentile(a, [10 90], axis=(0,1)) 形状 (2, …) 一致。
   返回：0 维张量（当 axis=nil 且 keepdims=nil）、形状 (1 1 ... 1)
         的张量（当 axis=nil 且 keepdims=t）、或降维后的张量。"
  (setf tensor (ensure-vt tensor))
  ;; ---- 分位点序列：逐个算再沿首轴堆叠（对标 numpy 的 q 数组语义）----
  (when (or (null percentile)
            (consp percentile)
            (and (vectorp percentile) (not (stringp percentile))))
    (let ((qs (if (null percentile) nil (coerce percentile 'list))))
      (unless qs
        (error "vt-percentile: percentile 序列不能为空"))
      (return-from vt-percentile
        (apply #'vt-stack 0 (mapcar (lambda (q)
                              (vt-percentile tensor q :axis axis
                                             :keepdims keepdims
                                             :interpolation interpolation))
                            qs)))))
  ;; ---- 多轴 / 单元素列表：折成 (H, D) 后复用单轴内核（与 VT-MEDIAN 同路）----
  ;; (vt-normalize-axis AXIS RANK) 只认整数；这里若直接把 '(0 1) 传下去，
  ;; 下游 (= I AX) 会抛「The value (0 1) is not of type REAL」—— 内部类型
  ;; 泄漏，用户看不出是轴的问题。numpy 的 percentile 支持轴元组，故补齐。
  (when (listp axis)
    (let ((axes (vt-normalize-axes axis (length (vt-shape (ensure-vt tensor))))))
      (cond ((null axes) (setf axis nil))
            ((null (cdr axes)) (setf axis (car axes)))
            (t (multiple-value-bind (two target)
                   (%fold-reduce-axes (ensure-vt tensor) axes keepdims)
                 (return-from vt-percentile
                   (vt-reshape (vt-percentile two percentile :axis 1
                                              :interpolation interpolation)
                               target)))))))
  (when (%cx-reject tensor percentile)
    (error "vt-percentile: 不支持复数输入（numpy 同样拒绝）。见 CONVENTIONS §16.11"))
  (with-float-safe
    (unless (realp percentile)
      (error "vt-percentile: percentile 必须为实数，得到 ~a (type ~a)"
             percentile (type-of percentile)))
    (unless (<= 0 percentile 100)
      (error "vt-percentile: percentile 必须在 [0, 100] 内，得到 ~a"
             percentile))
    (unless (member interpolation '(:linear :lower :higher :midpoint :nearest))
      (error "vt-percentile: interpolation 必须是 :linear/:lower/:higher/:midpoint/:nearest 之一，得到 ~a"
             interpolation))
    (let ((q (/ percentile 100.0d0)))
      (if axis
          ;; ---- 轴归约 ----
          (let* ((shape (vt-shape tensor))
                 (rank (length shape))
                 (ax (vt-normalize-axis axis rank))
                 (out-shape (if keepdims
                                (loop for d in shape for i from 0
                                      collect (if (= i ax) 1 d))
                                (loop for d in shape for i from 0
                                      unless (= i ax) collect d)))
                 (result (vt-zeros out-shape :dtype :float64))
                 (out-strides (vt-strides result)))
            (vt-do-each (ptr val result)
              (declare (ignore val))
              (let* ((out-idx (vt-unravel-index ptr out-shape out-strides))
                     (specs
                       (loop for i from 0 below rank
                             for out-i = (cond ((= i ax) nil)
                                               (keepdims i)
                                               ((< i ax) i)
                                               (t (1- i)))
                             collect (if (null out-i)
                                         '(:all)
                                         (list (nth out-i out-idx)))))
                     (fiber (apply #'vt-slice tensor specs))
                     (fs (vt-size fiber)))
                (setf (aref (vt-data result) ptr)
                      (if (zerop fs)
                          ;; v0.4.x：归约区为空 → numpy ValueError 语义
                          (error "vt-percentile: zero-size array to reduction operation percentile which has no identity（numpy 语义）")
                          ;; v0.4.10：fiber 不再整根排序，改 quickselect。
                          (multiple-value-bind (buf m has-nan)
                              (%nan-free-double-buffer fiber)
                            (if (or has-nan (zerop m))
                                (vt-get-nan :float64)
                                (%percent-double-buffer buf m q interpolation)))))))
            result)
          ;; ---- 全局归约 ----
          (let* ((in-shape (vt-shape tensor))
                 (rank (length in-shape))
                 (flat (vt-flatten tensor))
                 (size (vt-size flat))
                 (out-shape (if keepdims
                                (make-list rank :initial-element 1)
                                nil)))
            (if (zerop size)
                ;; v0.4.x：numpy 对空数组 percentile 抛 ValueError
                ;; （zero-size array to reduction operation percentile
                ;;   which has no identity），不再返回 NaN。
                (error "vt-percentile: zero-size array to reduction operation percentile which has no identity（numpy 语义）")
                ;; v0.4.10：quickselect 取分位（不再全排序）。
                (multiple-value-bind (buf m has-nan) (%nan-free-double-buffer tensor)
                  (if has-nan
                      (make-vt out-shape (vt-get-nan :float64) :dtype :float64)
                      (make-vt out-shape
                               (%percent-double-buffer buf m q interpolation)
                               :dtype :float64)))))))))

(defun vt-quantile (tensor q &key axis keepdims (interpolation :linear))
  "计算分位数（对标 numpy.quantile）。
   Q 可以是实数，也可以是**实数序列**（list / vector）；序列结果沿新的首轴
   堆叠，形状 (分位点个数, 其余维…)，与 numpy 一致。
   单个实数 Q 必须在 [0, 1] 内：
     - 0.0  → 最小值
     - 0.5  → 中位数
     - 1.0  → 最大值
     越界（<0 或 >1）报错；NaN 亦报错（NaN 不满足 <= 比较）。
   等价于 (vt-percentile tensor (* q 100) ...)。
   INTERPOLATION 含义见 vt-percentile；KEEPDIMS 语义见 vt-percentile。"
  (when (or (consp q) (and (vectorp q) (not (stringp q))))
    (let ((qs (coerce q 'list)))
      (unless qs
        (error "vt-quantile: q 序列不能为空"))
      (return-from vt-quantile
        (apply #'vt-stack 0 (mapcar (lambda (qq)
                              (vt-quantile tensor qq :axis axis
                                           :keepdims keepdims
                                           :interpolation interpolation))
                            qs)))))
  (when (%cx-reject tensor q)
    (error "vt-quantile: 不支持复数输入（numpy 同样拒绝）。见 CONVENTIONS §16.11"))
  (unless (realp q)
    (error "vt-quantile: q 必须为实数，得到 ~a (type ~a)"
           q (type-of q)))
  (unless (<= 0 q 1)
    (error "vt-quantile: q 必须在 [0, 1] 内，得到 ~a" q))
  (vt-percentile tensor (* q 100)
                 :axis axis
                 :keepdims keepdims
                 :interpolation interpolation))

(defun vt-ptp (tensor &key axis keepdims)
  "峰谷差 max - min（对标 numpy.ptp）。

   axis / keepdims 语义同 vt-amax：axis=nil 为全归约，
   结果恒为**张量**（全归约时是 0 维 vt，见 CONVENTIONS §6.5）。

   布尔输入报错（CONVENTIONS §17.3、§17.10.13）：峰谷差本身就是一个减法，
   numpy 明确拒绝（`TypeError: numpy boolean subtract, the - operator, is
   not supported`）。原实现的 `:axis` 分支走 `vt--`（报的是正确的布尔
   减法消息），非 axis 分支写成 `(- (vt-item …) (vt-item …))`，而
   `(vt-item bool标量)` 自 §17.8 起返回 T/NIL —— 于是同一个函数在两个
   分支上报两种错：一个是「布尔减法未定义」，另一个是
   「The value T is not of type NUMBER」。后者是内部类型泄漏，用户既
   看不出是布尔的问题，也不知道该换成什么。

   示例：
     (vt-ptp (vt-from-sequence '((1 2) (3 5))))            ; => 0 维 vt，值 4
     (vt-ptp (vt-from-sequence '((1 2) (3 5))) :axis 0)    ; => [2 3]
     (vt-ptp (vt-from-sequence '((1 2) (3 5))) :keepdims t) ; => shape (1 1)"
  (let ((tv (ensure-vt tensor)))
    (when (eq (vt-dtype tv) :bool)
      (error "vt-ptp: 布尔张量不支持峰谷差（numpy 同样拒绝：布尔减法未定义）。 ~
              要计数请用 vt-count-nonzero，要看相邻差异请用 vt-diff（相邻异或）； ~
              见 CONVENTIONS §17.3"))
    ;; 两条分支都走 vt--：全归约时 vt-amax/vt-amin 返回 0 维 vt，
    ;; 相减仍是 0 维 vt。原实现用 (vt-item …) 取标量再相减，得到的是
    ;; Lisp 数 —— 违反 §6.5「张量函数一律返回 vt」，也让 :keepdims 无处可放。
    (vt-- (vt-amax tv :axis axis :keepdims keepdims)
          (vt-amin tv :axis axis :keepdims keepdims))))

(defun %histogram-bucket (edges-vec n val)
  "在升序边界向量 EDGES-VEC（长度 N）上定位 VAL 所属 bin 的下标。

  返回 NIL 表示落在 [edges[0], edges[n-1]] 之外（不计入，对标 numpy）；
  否则返回 0..n-2。边界语义同 numpy 的 searchsorted(side='right')-1：
  恰好等于某条内部边界时归入**右侧** bin，等于最后一条边界时归入最后一个 bin。
  EDGES-VEC 的下标 n-1 是最后一条边界。"
  (declare (type (simple-array double-float (*)) edges-vec) (type fixnum n))
  ;; NaN 不属于任何箱。不显式拦的话它会从两侧比较里漏过去（NaN 与任何数
  ;; 的 < / > 都是假），一路走到二分末尾落进**最后一个箱** —— numpy 是丢弃。
  (when (%nan-p val)
    (return-from %histogram-bucket nil))
  (when (or (< (coerce val 'double-float) (aref edges-vec 0))
            (> (coerce val 'double-float) (aref edges-vec (1- n))))
    (return-from %histogram-bucket nil))
  ;; 最后一个 bin 单独处理：val == edges[n-1] 时 floor 会越界
  (when (>= (coerce val 'double-float) (aref edges-vec (1- n)))
    (return-from %histogram-bucket (- n 2)))
  (let ((lo 0) (hi (1- n)))
    (declare (type fixnum lo hi))
    ;; 不变式：edges[lo] <= val（且 lo 是满足该式的**最大**下标），edges[hi] > val
    (loop while (> hi (1+ lo)) do
      (let ((mid (ash (+ lo hi) -1)))
        (declare (type fixnum mid))
        ;; 等于内部边界时走「右侧」bin，故 val < edges[mid] 才收窄上界
        (if (< (coerce val 'double-float) (aref edges-vec mid))
            (setf hi mid)
            (setf lo mid))))
    lo))

(defun %histogram-total (hist)
  "累加器 HIST 的元素之和（权重之和，无权重时即样本数）。"
  (let ((total (if (and (plusp (length hist)) (floatp (aref hist 0))) 0.0d0 0)))
    (dotimes (i (length hist) total)
      (setf total (+ total (aref hist i))))))

(defun %histogram-density! (hist widths total)
  "原地把 HIST 归一化成密度：hist[i] / (TOTAL × WIDTHS[i])。
   WIDTHS 逐箱给出宽度 —— 显式边界序列的箱宽可以不相等，用平均宽度归一
   会让不均匀的边界序列算出「总和不为 1」的密度。
   numpy 在 TOTAL = 0（空采样或权重全零）时给出 0/0 = NaN，而不是 0 ——
   「没有数据」与「密度为零」是两件事，返回 0 会把前者伪装成后者（§17.10.21）。"
  (if (or (zerop total)
          (some (lambda (w) (not (plusp w))) (coerce widths 'list)))
      (dotimes (i (length hist))
        (setf (aref hist i) (vt-get-nan :float64)))
      (dotimes (i (length hist))
        (setf (aref hist i) (/ (coerce (aref hist i) 'double-float)
                               (* total (aref widths i))))))
  hist)

(defun vt-histogram (tensor &key bins range density weights)
  "直方图统计（对标 numpy.histogram）。返回两个值：counts 与 edges。

  BINS 接受两种形态（与 numpy 一致）：
    正整数（缺省 10）—— 在 [data-min, data-max] 上等宽切分 BINS 个箱，
        边界由 RANGE 或数据极值决定；counts 长度为 BINS。
        空输入且未给 RANGE 时取 numpy 的缺省区间 [0, 1)（见下）。
    边界序列（list / vector / vt，至少 2 个元素且严格递增）—— 直接作为
        箱边界；counts 长度为 边界数-1。区间 [edges[0], edges[-1]] 之外的
        元素**不计入**，恰好等于内部边界的元素归入右侧箱，等于最后一条
        边界的元素归入最后一个箱（对标 numpy 的 searchsorted side='right'）。
        此时 RANGE 被忽略（numpy 同样忽略并给出 DeprecationWarning）。
    BINS 是浮点/复数等非整数标量时报错（numpy 抛 TypeError：bins 必须是
    整数或边界序列）—— 不落到「边界序列」分支去，否则会得到
    「边界序列至少需要 2 个元素」这种指错方向的错误。

  WEIGHTS（新增，对标 numpy 的 weights=）：与 TENSOR 形状**完全相同**的
  实数权重，逐元素配对累加。此时 counts 不再是样本数而是权重之和：
  整型/布尔权重 → :int64，浮点权重 → :float64（numpy 的 result_type 规则）。

  counts 的 dtype：整数计数为 :int64；DENSITY=t 或浮点 WEIGHTS 时为 :float64。
  DENSITY=t 时归一化为 hist[i]/(总计×箱宽)；**总计为 0 时全部给 NaN**
  （numpy 是 0/0），因为「没有样本」不等于「密度为零」。EDGES 恒为 :float64。

  NaN/Inf：自动确定范围（未给 RANGE）时要求输入全为有限值，否则报错
  （numpy 抛 ValueError）；显式 RANGE 时区间外的值（含 NaN）自然被丢弃。
  复数输入报错（numpy 同样拒绝）。

  等宽箱的边界一律在 double-float 上按 `min + i×(max-min)/bins` 计算，
  与 numpy 的 linspace 逐位一致；除 R 外不保留有理数精度（整数输入与
  浮点输入必须给出同一组边界，见 CONVENTIONS §17.10.23）。

  示例：
    (nth-value 0 (vt-histogram (vt-arange 10) :bins 5))            ; => 各箱计数
    (nth-value 1 (vt-histogram (vt-arange 10) :bins '(0 2 5 9)))   ; => (0 2 5 9)"
  (setf tensor (ensure-vt tensor))
  (when weights (setf weights (ensure-vt weights)))
  (when (%cx-reject tensor)
    (error "vt-histogram: 不支持复数输入（numpy 同样拒绝）。见 CONVENTIONS §16.11"))
  (when (and weights (%cx-any-p weights))
    (error "vt-histogram: weights 不支持复数（numpy 同样拒绝）。"))
  (with-float-safe
    (let* ((flat (vt-flatten tensor))
           (data (vt-data flat))
           (size (vt-size flat))
           (bins (or bins 10))
           ;; ---- WEIGHTS 归一：形状必须与输入完全一致（numpy 也这么要求），
           ;;      展平后按同一逻辑顺序逐元素配对 ----
           (w-flat (when weights (vt-flatten weights)))
           (w-dt (when weights (vt-dtype w-flat)))
           (w-data (when weights (vt-data w-flat)))
           ;; 整型/布尔权重 → int64 计数（numpy 保持整数）；浮点权重 → double
           (w-float (and weights
                         (not (or (vt-int-dtype-p w-dt) (eq w-dt :bool)))))
           (counts-dtype (cond (density :float64) (w-float :float64) (t :int64))))
      (when (and weights (not (equal (vt-shape weights) (vt-shape tensor))))
        (error "vt-histogram: weights 形状 ~a 与输入 ~a 不一致（numpy 要求完全相同）"
               (vt-shape weights) (vt-shape tensor)))
      (flet ((weight-at (i)
               ;; 无权重 → 1（计数语义）；有权重 → 取该元素并转成累加器类型
               (if w-data
                   (if w-float
                       (coerce (aref w-data i) 'double-float)
                       (coerce (aref w-data i) 'integer))
                   (if w-float 1.0d0 1)))
             (finish (hist edges widths)
               (let ((total (%histogram-total hist)))
                 (when density
                   (%histogram-density! hist widths total))
                 (values (vt-from-sequence (coerce hist 'list) :dtype counts-dtype)
                         (vt-from-sequence edges :dtype :float64)))))
        (cond
          ;; ---------------- 非整数 BINS：可能是边界序列，也可能是错参数 -------
          ((not (integerp bins))
           (when (numberp bins)
             (error "vt-histogram: bins (~a) 必须是正整数或严格递增的边界序列（numpy 同样拒绝浮点 bins）"
                    bins))
           (let* ((edge-vt (vt-astype (ensure-vt bins) :float64))
                  (edge-list (vt-to-list (vt-flatten edge-vt)))
                  (n (length edge-list))
                  (ev (make-array n :element-type 'double-float))
                  (counts (make-array (max (1- n) 0) :initial-element
                                      (if w-float 0.0d0 0))))
             (when (< n 2)
               (error "vt-histogram: 边界序列至少需要 2 个元素，得到 ~a 个" n))
             (dotimes (i n)
               (setf (aref ev i) (coerce (nth i edge-list) 'double-float)))
             (loop for i from 1 below n
                   do (unless (< (aref ev (1- i)) (aref ev i))
                        (error "vt-histogram: 边界序列必须严格递增（第 ~a 个边界 ~a 不大于前一个 ~a）"
                               i (aref ev i) (aref ev (1- i)))))
             (loop for i from 0 below size
                   for bi = (%histogram-bucket ev n (aref data i))
                   when bi do (incf (aref counts bi) (weight-at i)))
             (finish counts (coerce ev 'list)
                     (let ((w (make-array (max (1- n) 0) :element-type 'double-float)))
                       (dotimes (i (max (1- n) 0) w)
                         (setf (aref w i) (- (aref ev (1+ i)) (aref ev i))))))))
          ;; ---------------- 等宽箱 ----------------
          (t
           (unless (plusp bins)
             (error "vt-histogram: bins (~a) 必须是正整数或严格递增的边界序列" bins))
           (let* ((data-min nil)
                  (data-max nil))
             (if range
                 (progn
                   (unless (and (listp range) (= (length range) 2))
                     (error "vt-histogram: range 必须是 (min max) 二元列表，得到 ~a"
                            range))
                   (setf data-min (first range)
                         data-max (second range))
                   (unless (< data-min data-max)
                     (error "vt-histogram: range 中 max (~a) 必须严格大于 min (~a)"
                            data-max data-min)))
                 (cond
                   ;; 空输入：numpy 的 _get_outer_edges 用 [0, 1) —— 没有值可归约，
                   ;; 但「没有最小值」不等于「不能分箱」。原先这里直接去取 amin，
                   ;; 于是 vt-AMIN 的内部错误代替了 (0 0 0) 的结果（§17.10.23）。
                   ((zerop size)
                    (setf data-min 0d0
                          data-max 1d0))
                   (t
                    (unless (vt-item (vt-all (vt-isfinite tensor)))
                      (error "vt-histogram: 自动确定 bin 范围需要有限输入"))
                    ;; %ITEM-NUMBER 而不是 VT-ITEM：:bool 输入时 VT-ITEM 给 T/NIL
                    ;; （§17.8 逻辑视图），下面 (- data-max data-min) 直接把 NIL 丢进
                    ;; 算术会报 "NIL is not of type NUMBER"。numpy 的 histogram(bool)
                    ;; 正常工作（按 0/1 数值分箱），所以这里必须取数值视图。
                    (setf data-min (coerce (%item-number (vt-item (vt-amin tensor)))
                                           'double-float)
                          data-max (coerce (%item-number (vt-item (vt-amax tensor)))
                                           'double-float))
                    (when (= data-min data-max)
                      ;; 全等值：两侧各让 0.5 造出一个宽度。必须是 0.5d0 ——
                      ;; 原来写的是 0.5s0（单精度），1e8 以上 |v|±0.5 在单精度里
                      ;; 根本不可表示，于是 data-min 与 data-max 仍相等、再被
                      ;; (coerce … 'double-float) 截断，边界退化成三个同一个数；
                      ;; 1e18 时连比较都失败，样本一个都没落进箱（§17.10.23）。
                      (setf data-min (- data-min 0.5d0)
                            data-max (+ data-max 0.5d0))
                      ;; 扩完还相等说明该量级下 ±0.5 不可表示（如 1e18），
                      ;; 箱宽会是 0 —— numpy 同样在这时报「range 太小」。
                      (when (= data-min data-max)
                        (error "vt-histogram: 数据范围 (~a) 太小，无法在 double-float 上切出 ~a 个箱（numpy 同样拒绝）"
                               (%item-number (vt-item (vt-amin tensor))) bins))))))
             ;; BIN-WIDTH 必须是 double：RANGE 给整数且整除时 `(/ 2 2)` 是
             ;; **精确整数** 1，后面的宽度数组（density 用）是 double 数组，
             ;; 直接写进去会报 "The value 1 is not of type DOUBLE-FLOAT"。
             (let* ((bin-width (coerce (/ (- data-max data-min) bins)
                                       'double-float))
                    (hist (make-array bins :initial-element (if w-float 0.0d0 0)))
                    (edges (make-array (1+ bins) :element-type t)))
               (loop for i from 0 to bins do
                 (setf (aref edges i) (+ data-min (* i bin-width))))
               (loop for i from 0 below size
                     for val = (aref data i)
                     when (and (>= val data-min) (<= val data-max))
                       do (let ((bi (if (= val data-max)
                                        (1- bins)
                                        (floor (- val data-min) bin-width))))
                            (incf (aref hist bi) (weight-at i))))
               (finish hist (coerce edges 'list)
                       (let ((w (make-array bins :element-type 'double-float)))
                         (dotimes (i bins w) (setf (aref w i) bin-width))))))))))))

;;; ------------------------------------------------------------------
;;; 排序
;;; ------------------------------------------------------------------

(defun vt-sort (tensor &key (axis -1))
  "升序排序（对标 numpy.sort）。AXIS 缺省 -1；NaN 排在末尾。"
  ;; ===== 快路径：axis=nil 且输入连续 =====
  ;; 展平后就是一整段连续 run，直接原地排序；结果仍是一维（与原实现一致）。
  (setf tensor (ensure-vt tensor))
  (when (%cx-any-p tensor)
    (return-from vt-sort (%cx-op-sort tensor :axis axis)))
  (when (and (null axis) (plusp (vt-size tensor)) (vt-contiguous-p tensor))
    (let ((r (vt-copy (vt-flatten tensor))))
      (when (%sort-fibers (vt-data r) (the fixnum (vt-size r)) 1)
        (return-from vt-sort r))))
  (if axis
      (let* ((shape (vt-shape tensor))
             (rank (length shape))
             (ax (vt-normalize-axis axis rank))
             (ax-dim (nth ax shape))
             (in-strides (vt-strides tensor))
             (in-offset (vt-offset tensor))
             (in-data (vt-data tensor))
             (result (vt-copy tensor))
             (out-strides (vt-strides result))
             (out-data (vt-data result)))
        ;; ===== 快路径：排序轴是最后一维 + 结果连续 =====
        ;; 此时每个 fiber 在 result 缓冲区里就是一段**连续 run**，
        ;; 可以直接原地排序，无需 list 化。判定不成立则落到下方通用路径。
        (when (and (= ax (1- rank))
                   (plusp ax-dim)
                   (eq (vt-offset result) 0)
                   (vt-contiguous-p result))
          (when (%sort-fibers out-data ax-dim
                              (the fixnum (truncate (the fixnum (vt-size result)) ax-dim)))
            (return-from vt-sort result)))
        ;; ===== 快路径 2：排序轴不是最后一维 =====
        ;; 先把 AX 转置到末尾（零拷贝视图）再整块连续化，于是每个 fiber 都是
        ;; 连续 run，直接复用 %sort-fibers 的基数/归并内核，最后转置回原轴序。
        ;; 旧实现在这里对每个 fiber 走 `vt-numpy-sort` 的 list 路径
        ;; （1000×1000 :axis 0 实测 44.5ms，numpy 同规模约 1.6ms）。
        ;; 结果与旧路径逐位一致：排序语义沿 AX，其余轴次序不变。
        (when (and (> rank 1) (/= ax (1- rank)) (plusp ax-dim))
          (let* ((perm (append (loop for i from 0 below rank
                                     unless (= i ax) collect i)
                               (list ax)))
                 (invperm (make-list rank :initial-element 0))
                 (tw (vt-copy (vt-transpose tensor perm))))
            (declare (type list perm invperm))
            (loop for i from 0 below rank
                  for p in perm do (setf (nth p invperm) i))
            (when (%sort-fibers (vt-data tw) ax-dim
                                (the fixnum (truncate (the fixnum (vt-size tw)) ax-dim)))
              (return-from vt-sort
                (vt-copy (vt-transpose tw invperm))))))
        (labels ((recurse (depth in-ptr out-ptr)
                   (cond ((< depth ax)
                          (let ((dim (nth depth shape))
                                (in-stride (nth depth in-strides))
                                (out-stride (nth depth out-strides)))
                            (loop for i from 0 below dim do
                              (recurse (1+ depth)
                                       (+ in-ptr (* i in-stride))
                                       (+ out-ptr (* i out-stride))))))
                         ((= depth ax)
                          ;; v0.4.1 修复（差分测试 R2 根因）：此前 depth=ax
                          ;; 时只排序「第一个」尾部位置的切片，从未遍历 axis
                          ;; 之后的维度，导致非末轴排序静默失效
                          ;;（vt-sort :axis 0 返回原矩阵）。镜像 vt-argsort
                          ;; 的结构，遍历尾部维度并对每个切片排序。
                          (let* ((in-stride (nth ax in-strides))
                                 (out-stride (nth ax out-strides))
                                 (tail-dims (subseq shape (1+ ax)))
                                 (tail-size (reduce #'* tail-dims :initial-value 1))
                                 (tail-in-strides (subseq in-strides (1+ ax)))
                                 (tail-out-strides (subseq out-strides (1+ ax))))
                            (dotimes (tail-i tail-size)
                              (let ((extra-in 0) (extra-out 0) (rem tail-i))
                                (loop for idx from (1- (length tail-dims)) downto 0
                                      for dim = (nth idx tail-dims)
                                      for is = (nth idx tail-in-strides)
                                      for os = (nth idx tail-out-strides)
                                      do (multiple-value-bind (q r) (floor rem dim)
                                           (incf extra-in (* r is))
                                           (incf extra-out (* r os))
                                           (setf rem q)))
                                (let* ((vals (loop for i from 0 below ax-dim
                                                   for off = (+ in-ptr extra-in (* i in-stride))
                                                   collect (aref in-data off)))
                                       (sv (vt-numpy-sort vals #'<)))
                                  (loop for val in sv
                                        for off = (+ out-ptr extra-out) then (+ off out-stride)
                                        do (setf (aref out-data off) val)))))))
                         (t nil))))
          (recurse 0 in-offset 0))
        result)
      (let* ((flat (vt-flatten tensor))
             (data (coerce (vt-data flat) 'list)))
        (vt-from-sequence (vt-numpy-sort data #'<) :dtype (vt-dtype tensor)))))

(defun vt-argsort (tensor &key (axis -1))
  "返回升序排序后的下标（对标 numpy.argsort）。AXIS 缺省 -1。"
  (setf tensor (ensure-vt tensor))
  (when (%cx-any-p tensor)
    (return-from vt-argsort (%cx-op-argsort tensor :axis axis)))
  (with-float-safe
    (if (null axis)
        (let* ;; v0.4.4：改用 vt-contiguous 而不是 vt-ravel —— vt-ravel 对
              ;; 连续输入返回**保留原 offset** 的视图，而旧代码直接
              ;; (aref in-data i) 从 0 开始读，于是带 offset 的切片会静默
              ;; 返回错误下标（实测 (vt-argsort (slice [100 200 300 5 1 9] 3..6)
              ;; :axis nil) 返回 (0 1 2)，numpy 是 (1 0 2)）。
              ;; vt-contiguous 保证 offset=0、stride=1。
              ((c (vt-contiguous (vt-flatten tensor)))
               (n (vt-size c))
               (idx (and (plusp n) (%argsort-fiber (vt-data c) 0 1 n))))
          (if idx
              (%make-vt :data idx :shape (list n) :strides '(1)
                        :offset 0 :dtype :int64)
              ;; ---- 回退：元素类型不在内核支持集内，走原 list 路径 ----
              (let* ((in-data (vt-data c))
                     (pairs (loop for i from 0 below n
                                  collect (cons (aref in-data i) i)))
                     (non-nans '())
                     (nans '()))
                (dolist (p pairs) (if (%nan-p (car p)) (push p nans) (push p non-nans)))
                (setf non-nans (stable-sort (nreverse non-nans) #'< :key #'car)
                      nans (nreverse nans))
                (%make-vt :data (make-array n :element-type '(signed-byte 64)
                                              :initial-contents
                                              (mapcar #'cdr (append non-nans nans)))
                          :shape (list n) :strides '(1) :offset 0 :dtype :int64))))
        (let* ((shape (vt-shape tensor))
               (rank (length shape))
               (ax (vt-normalize-axis axis rank))
               (ax-dim (nth ax shape))
               (in-strides (vt-strides tensor))
               (in-offset (vt-offset tensor))
               (in-data (vt-data tensor))
               (result (vt-zeros shape :dtype :int64))
               (out-strides (vt-strides result))
               (out-data (vt-data result)))
          (labels
              ((recurse (depth in-ptr out-ptr)
                 (cond ((< depth ax)
                        (let ((dim (nth depth shape))
                              (in-stride (nth depth in-strides))
                              (out-stride (nth depth out-strides)))
                          (dotimes (i dim)
                            (recurse (1+ depth)
                                     (+ in-ptr (* i in-stride))
                                     (+ out-ptr (* i out-stride))))))
                       ((= depth ax)
                        (let* ((in-stride (nth ax in-strides))
                               (out-stride (nth ax out-strides))
                               (tail-dims (subseq shape (1+ ax)))
                               (tail-size (reduce #'* tail-dims :initial-value 1))
                               (tail-in-strides (subseq in-strides (1+ ax)))
                               (tail-out-strides (subseq out-strides (1+ ax))))
                          (dotimes (tail-i tail-size)
                            (let ((extra-in 0)
                                  (extra-out 0)
                                  (rem tail-i))
                              (loop for idx from (1- (length tail-dims)) downto 0
                                    for dim = (nth idx tail-dims)
                                    for is = (nth idx tail-in-strides)
                                    for os = (nth idx tail-out-strides)
                                    do (multiple-value-bind (q r) (floor rem dim)
                                         (incf extra-in (* r is))
                                         (incf extra-out (* r os)) (setf rem q)))
                              ;; v0.4.4：fiber 下标排序走间接归并内核
                              ;; （原为 per-fiber 的 cons list + stable-sort）
                              (let ((idx (and (plusp ax-dim)
                                              (%argsort-fiber in-data
                                                              (+ in-ptr extra-in)
                                                              in-stride ax-dim))))
                                (if idx
                                    (loop for pos across idx
                                          for off = out-ptr then (+ off out-stride)
                                          do (setf (aref out-data (+ off extra-out)) pos))
                                    ;; ---- 回退：原 list 路径 ----
                                    (let ((pairs (loop for pos from 0 below ax-dim
                                                       for off = (+ in-ptr (* pos in-stride) extra-in)
                                                       collect (cons (aref in-data off) pos)))
                                          (non-nans '()) (nans '()))
                                      (dolist (p pairs)
                                        (if (%nan-p (car p))
                                            (push p nans)
                                            (push p non-nans)))
                                      (setf non-nans (stable-sort (nreverse non-nans) #'< :key #'car)
                                            nans (nreverse nans))
                                      (loop for (val . pos) in (append non-nans nans)
                                            for off = out-ptr then (+ off out-stride)
                                            do (setf (aref out-data (+ off extra-out)) pos)))))))))
                       (t nil))))
            (recurse 0 in-offset 0))
          result))))

;;; ------------------------------------------------------------------
;;; nan 感知统计
;;; ------------------------------------------------------------------

;;; ==================================================================
;;; NaN 归约的单趟内核（v0.4.9）
;;;
;;; 原实现把 nanmean / nanvar 全部拆成「整趟中间张量」流水线：
;;;   nanmean = isnan + logical-not + where + sum + sum + map   （6 趟）
;;;   nanvar  = 上面 6 趟 × 2 + map + mul + sum + map + map     （10+ 趟）
;;; 1M double 实测 nanmean 108ms / nanvar 331ms（numpy 8ms / 12ms）。
;;; 这里把「求和 + 计数」与「离差平方和」各压成一次特化扫描 ——
;;; 累加顺序与 vt-sum 的顺序累加完全一致，故结果逐位相同。
;;; ==================================================================

(defun %nan-prepare (tensor dt)
  "把输入规整为**连续**的 DT 浮点张量（DT 为 :float64 / :float32）。"
  (let ((v (ensure-vt tensor)))
    (cond ((not (eq (vt-dtype v) dt)) (vt-astype v dt))
          ((vt-contiguous-p v) v)
          (t (vt-contiguous v)))))

(defmacro %nan-sum-count-body (lt d off n acc cnt)
  "SUM/COUNT 扫描体（顺序累加，NaN 跳过）。"
  `(let ((dd (the (simple-array ,lt (*)) ,d))
         (p (the fixnum ,off))
         (nn (the fixnum ,n))
         (a (coerce 0 ',lt))
         (c 0))
     (declare (type (simple-array ,lt (*)) dd)
              (type fixnum p nn c)
              (type ,lt a))
     (dotimes (i nn)
       (declare (type fixnum i))
       (let ((x (aref dd (the fixnum (+ p i)))))
         (unless (/= x x)
           (incf a x)
           (incf c))))
     (setf ,acc a ,cnt c)))

(defun %nan-sum-count (flat dt)
  "顺序累加非 NaN 元素，返回 (values 和 计数)。

   WITH-FLOAT-SAFE 必须包住整个扫描：SBCL 的浮点比较用 UCOMISD，
   遇到 NaN 会置 invalid 并**触发陷阱**（`(/= nan nan)` 直接抛
   FLOATING-POINT-INVALID-OPERATION），这与 C 的 quiet compare 不同。
   切换 FP 控制字只在进出各一次，不在逐元素路径上。"
  (with-float-safe
    (let ((d (vt-data flat)) (off (vt-offset flat)) (n (vt-size flat))
          (acc nil) (cnt nil))
      (if (eq dt :float32)
          (%nan-sum-count-body single-float d off n acc cnt)
          (%nan-sum-count-body double-float d off n acc cnt))
      (values acc cnt))))

(defmacro %nan-sumsq-body (lt d off n mean acc)
  "离差平方和扫描体。NaN 位复刻原实现的 (* (* (- 0 mean)^2) 0) 语义
   （mean 为 Inf 时该位贡献 NaN，与原 vt-* 掩码相乘结果一致）。"
  `(let ((dd (the (simple-array ,lt (*)) ,d))
         (p (the fixnum ,off))
         (nn (the fixnum ,n))
         (m (the ,lt ,mean))
         (a (coerce 0 ',lt)))
     (declare (type (simple-array ,lt (*)) dd)
              (type fixnum p nn)
              (type ,lt m a))
     (dotimes (i nn)
       (declare (type fixnum i))
       (let ((x (aref dd (the fixnum (+ p i)))))
         (if (/= x x)
             (let ((z (- (coerce 0 ',lt) m)))
               (incf a (* (* z z) (coerce 0 ',lt))))
             (let ((z (- x m)))
               (incf a (* z z))))))
     (setf ,acc a)))

(defun %nan-sumsq (flat dt mean)
  ;; 同 %nan-sum-count：NaN 比较需要屏蔽 invalid 陷阱。
  (with-float-safe
    (let ((d (vt-data flat)) (off (vt-offset flat)) (n (vt-size flat)) (acc nil))
      (if (eq dt :float32)
          (%nan-sumsq-body single-float d off n mean acc)
          (%nan-sumsq-body double-float d off n mean acc))
      acc)))

(defmacro %sumsq-all-body (lt d off n mean acc)
  "离差平方和扫描体（**不跳过 NaN**，供 vt-var 用：var 里 NaN 必须传播）。"
  `(let ((dd (the (simple-array ,lt (*)) ,d))
         (p (the fixnum ,off))
         (nn (the fixnum ,n))
         (m (the ,lt ,mean))
         (a (coerce 0 ',lt)))
     (declare (type (simple-array ,lt (*)) dd)
              (type fixnum p nn)
              (type ,lt m a))
     (dotimes (i nn)
       (declare (type fixnum i))
       (let ((z (- (aref dd (the fixnum (+ p i))) m)))
         (incf a (* z z))))
     (setf ,acc a)))

(defun %sumsq-all (flat dt mean)
  "FLAT[0,size) 的 Σ(x-mean)²，**不跳过 NaN**（含 NaN 时结果为 NaN，由调用方
   沿传播路径自然得到）。与 %NAN-SUMSQ 的唯一差别就是没有那个跳过分支 ——
   vt-var 需要 NaN 传播，vt-nanvar 需要跳过，两个语义不能共用一个扫描。"
  (with-float-safe
    (let ((d (vt-data flat)) (off (vt-offset flat)) (n (vt-size flat)) (acc nil))
      (if (eq dt :float32)
          (%sumsq-all-body single-float d off n mean acc)
          (%sumsq-all-body double-float d off n mean acc))
      acc)))

(defun %nan-fast-p (axis keepdims final-dtype)
  "快路径判据：axis 全归约 + 目标 float32/64。KEEPDIMS 不影响选路（全归约
   时形状恒为 (1,…) 或空，两条路都对），故忽略。"
  (declare (ignore keepdims))
  (and (null axis)
       (or (eq final-dtype :float64) (eq final-dtype :float32))))

(defun %nan-scalar-result (out shape dt val op-name)
  (let ((res (if out
                 (vt-check-out out shape dt :op-name op-name)
                 (make-vt shape 0 :dtype dt))))
    (setf (aref (vt-data res) (vt-offset res)) val)
    res))

(defun vt-nanmean (tensor &key axis keepdims dtype out)
  "忽略 NaN 的算术平均。全为 NaN 的归约区结果为 NaN。

  dtype 语义（§4.2 H3「严格相等」）：结果 dtype = 输入浮点提升 + 显式 :dtype，
  **不由 out 决定**；out 的 dtype 必须精确等于结果 dtype。"
  (setf tensor (ensure-vt tensor))
  (when (%cx-any-p tensor)
    (return-from vt-nanmean (%cx-op-nanmean tensor :axis axis :keepdims keepdims :dtype dtype :out out)))
  (let* ((compute-dtype (if (eq (vt-dtype (ensure-vt tensor)) :float32) :float32 :float64))
         ;; 结果 dtype：输入提升 + 显式 :dtype（nan 族恒为浮点）
         (final-dtype (or dtype compute-dtype)))
    (if (%nan-fast-p axis keepdims final-dtype)
        ;; 单趟快路径（axis=nil）：一次扫描同时得到和与有效计数。
        (let* ((flat (%nan-prepare tensor final-dtype))
               (nan (vt-get-nan final-dtype))
               (shape (if keepdims
                          (make-list (length (vt-shape flat)) :initial-element 1)
                          nil)))
          (multiple-value-bind (sum cnt) (%nan-sum-count flat final-dtype)
            (let ((val (if (zerop cnt)
                           nan
                           (/ sum (coerce cnt (if (eq final-dtype :float32)
                                                  'single-float 'double-float))))))
              (%nan-scalar-result out shape final-dtype val "vt-nanmean"))))
    (let* ((mask (vt-isnan tensor))
         (not-nan (vt-logical-not mask))
         (zero (if (eq final-dtype :float32) 0.0s0 0.0d0))
         (nan (vt-get-nan final-dtype))
         (clean (vt-where mask zero tensor :dtype final-dtype))
         (count (vt-sum not-nan :axis axis :keepdims keepdims :dtype final-dtype))
         (sum (vt-sum clean :axis axis :keepdims keepdims :dtype final-dtype)))
    ;; out 硬契约校验前置：错误信息以 "vt-nanmean" 开头
    (when out
      (vt-check-out out (vt-shape sum) final-dtype :op-name "vt-nanmean"))
      (vt-map (lambda (s c) (if (<= c zero) nan (/ s c)))
              sum count :dtype final-dtype :out out)))))

(defun vt-nanvar (tensor &key axis keepdims (ddof 0) dtype out)
  "忽略 NaN 的方差。有效样本数 ≤ ddof 时结果为 NaN。

  dtype 语义同 vt-nanmean（§4.2 H3「严格相等」）。

  性能：axis=nil 走两趟特化内核（和+计数 → 离差平方和），
  原实现的 10+ 趟中间张量流水线在 1M double 上实测 331ms。"
  (setf tensor (ensure-vt tensor))
  (when (%cx-any-p tensor)
    (return-from vt-nanvar (%cx-op-nanvar tensor :axis axis :keepdims keepdims :ddof ddof :dtype dtype :out out)))
  (when (eq dtype :bool)
    ;; 与 VT-VAR 同一条判据（numpy 也拒绝）。这里不拦的话 `%BOOL-FLAG` 会把
    ;; 0.25 压成 1，静默给出「方差是否为 0」这种看着像答案的东西。
    (error "vt-nanvar: 方差结果不能是 :bool（布尔减法未定义，numpy 同样拒绝）。省略 :dtype 或指定 :float64。"))
  (let* ((compute-dtype (if (eq (vt-dtype (ensure-vt tensor)) :float32)
                            :float32 :float64))
         (final-dtype (or dtype compute-dtype)))
    (if (%nan-fast-p axis keepdims final-dtype)
        (with-float-safe
          (let* ((flat (%nan-prepare tensor final-dtype))
                 (nan (vt-get-nan final-dtype))
                 (zero (if (eq final-dtype :float32) 0.0s0 0.0d0))
                 (lt (if (eq final-dtype :float32) 'single-float 'double-float))
                 (shape (if keepdims
                            (make-list (length (vt-shape flat)) :initial-element 1)
                            nil)))
            (multiple-value-bind (sum cnt) (%nan-sum-count flat final-dtype)
              (let* ((cntf (coerce cnt lt))
                     (mean (if (zerop cnt) nan (/ sum cntf)))
                     (sum2 (if (zerop cnt) zero (%nan-sumsq flat final-dtype mean)))
                     (ddof-f (coerce ddof lt))
                     (div (if (< cntf ddof-f) zero (- cntf ddof-f)))
                     ;; 注意 cnt=0（全 NaN）时即使 ddof 为负、div>0，
                     ;; numpy 也返回 nan —— 不能因为 sum2 取 0 就给出 0/n。
                     (val (if (or (zerop cnt) (<= div zero)) nan (/ sum2 div))))
                (%nan-scalar-result out shape final-dtype val "vt-nanvar")))))
        (let* ((mask (vt-isnan tensor))
               (not-nan (vt-logical-not mask))
               (nan (vt-get-nan final-dtype))
               (zero (if (eq final-dtype :float32) 0.0s0 0.0d0))
               (clean (vt-where mask zero tensor :dtype final-dtype))
               (count (vt-sum not-nan :axis axis :keepdims keepdims :dtype final-dtype))
               (mean (vt-nanmean tensor :axis axis :keepdims t :dtype final-dtype))
               (sq-diff (vt-* (vt-map (lambda (c m) (* (- c m) (- c m)))
                                      clean mean :dtype final-dtype)
                              not-nan :dtype final-dtype))
               (sum2 (vt-sum sq-diff :axis axis :keepdims keepdims :dtype final-dtype))
               (ddof-f (coerce ddof (vt-dtype->lisp-type final-dtype)))
               (divisor (vt-map (lambda (c) (if (< c ddof-f) zero (- c ddof-f)))
                                count :dtype final-dtype)))
          (when out
            (vt-check-out out (vt-shape sum2) final-dtype :op-name "vt-nanvar"))
          (vt-map (lambda (s d) (if (<= d zero) nan (/ s d)))
                  sum2 divisor :dtype final-dtype :out out)))))

(defun vt-nanstd (tensor &key axis keepdims (ddof 0) dtype out)
  "忽略 NaN 的标准差（sqrt(vt-nanvar)）。dtype 语义同 vt-nanvar。"
  (setf tensor (ensure-vt tensor))
  (when (%cx-any-p tensor)
    (return-from vt-nanstd (%cx-op-nanstd tensor :axis axis :keepdims keepdims :ddof ddof :dtype dtype :out out)))
  (when (eq dtype :bool)
    ;; 成对一致性：VT-STD 早就该拒绝（本轮补上），VT-NANSTD 原来给出
    ;; `(0 1 1 0)` —— 同一份数据、同一个 `:dtype :bool`，一个报错一个
    ;; 静默把 0.5 压成 1。numpy 两个都抛 TypeError。
    (error "vt-nanstd: 标准差结果不能是 :bool（布尔减法未定义，numpy 同样拒绝）。省略 :dtype 或指定 :float64。"))
  (let* ((compute-dtype (if (eq (vt-dtype tensor) :float32) :float32 :float64))
         (final-dtype (or dtype compute-dtype)))
    (let ((var (vt-nanvar tensor :axis axis :keepdims keepdims :ddof ddof
                          :dtype final-dtype)))
      (setf var (vt-sqrt var :dtype final-dtype))
      (cond ((null out) var)
            ((eq var out) out)
            (t (vt-check-out out (vt-shape var) final-dtype :op-name "vt-nanstd")
               (vt-copy-into out var)
               out)))))

(defun %nanmedian-multi (tensor axis keepdims out)
  "实数：多轴 nanmedian。折叠成 2-D 后复用单轴内核，再重塑回目标形状。"
  (let* ((in (ensure-vt tensor))
         (axes (vt-normalize-axes axis (length (vt-shape in)))))
    (multiple-value-bind (two target) (%fold-reduce-axes in axes keepdims)
      (let ((res (vt-reshape (vt-nanmedian two :axis 1) target)))
        (cond ((null out) res)
              ((eq res out) out)
              (t (vt-check-out out target :float64 :op-name "vt-nanmedian")
                 (vt-copy-into out res)
                 out))))))

(defun vt-nanmedian (tensor &key axis keepdims out dtype)
  "忽略 NaN 的中位数（对标 numpy.nanmedian）。全为 NaN 的归约区结果为 NaN。
  结果 dtype 恒为 :float64（复数入参时保持复数 dtype）；out 必须形状/dtype 精确匹配。

   axis 接受 nil / 整数 / 整数列表。**多轴**（如 '(0 1)）已支持：
   折叠成 (H, D) 后复用单轴内核（见 %NANMEDIAN-FOLD-AXES），此前直接报
   「暂不支持多轴归约」而 numpy 是支持的。

   :dtype 契约（§16.13「禁止静默降级」）：
     实数输入 → 结果恒为 :float64（对标 numpy.nanmedian 的缺省口径），
                 显式给别的 dtype 一律报错，**不再静默忽略**；
     复数输入 → 必须是复数 dtype（:complex64/:complex128），给实数 dtype 报错。
   之所以要拦：修复前 `(vt-nanmedian z :dtype :float64)` 会**取实部**返回
   float64 —— 虚部被静默丢弃，正是 §16.13 列为「最危险」的那类失败。

   复数（§16.16）：按 (实部, 虚部) 字典序排序取中位，偶数个取中间两值均值；
   任一分量为 NaN 的元素视为缺失。复数分支在 complex-ops.lisp
   用同名 defun 覆盖本函数，重载本文件后复数会掉进实数内核（静默取实部）。"
  (setf tensor (ensure-vt tensor))
  (when (and dtype (null (%cx-any-p tensor)) (not (eq dtype :float64)))
    (error "vt-nanmedian: 实数输入的结果 dtype 恒为 :float64（对标 numpy.nanmedian），~
            收到 :dtype ~a。需要别的精度请对结果再 vt-astype。" dtype))
  (when (and dtype (%cx-any-p tensor) (not (member dtype '(:complex64 :complex128))))
    (error "vt-nanmedian: 复数输入的结果 dtype 必须是复数类型（:complex64 / :complex128），~
            收到 :dtype ~a —— 用实数 dtype 会把虚部静默丢掉。" dtype))
  (when (%cx-any-p tensor)
    (return-from vt-nanmedian
      (%cx-op-nanmedian (ensure-vt tensor)
                        :axis axis :keepdims keepdims :out out :dtype dtype)))
  (when (and axis (listp axis) (cdr axis))
    (return-from vt-nanmedian (%nanmedian-multi (ensure-vt tensor) axis keepdims out)))
  (with-float-safe
    (let* ((nan (vt-get-nan :float64))
           (in-data (vt-data tensor))
           (in-strides (vt-strides tensor))
           (in-offset (vt-offset tensor))
           (in-shape (vt-shape tensor))
           (rank (length in-shape)))
      (if (null axis)
          ;; v0.4.3 性能修复：原实现把非 NaN 值 push 进 list 再 sort ——
          ;; 1M 元素要 cons 1M 个 cell，实测 644ms（numpy.nanmedian 10.2ms）。
          ;; 改为「整体排序（NaN 稳定压尾）+ 从尾部数 NaN 个数」：
          ;; 一次 replace + 原地归并，零 cons，之后按下标直接取中位。
          ;; v0.4.10：quickselect 取代全排序（1M 134ms → ~16ms）。
          ;; 语义不变：忽略 NaN；全 NaN → nan。
          (multiple-value-bind (buf m has-nan) (%nan-free-double-buffer tensor)
            (declare (ignore has-nan))
            (let ((result (cond ((zerop m) nan)
                                ((oddp m) (%select-double buf m (floor m 2)))
                                (t (/ (+ (%select-double buf m (1- (/ m 2)))
                                         (%select-double buf m (/ m 2)))
                                      2.0d0)))))
              (if out
                  (progn
                    ;; 全局归约（axis=nil）：结果形状为 NIL（标量）。
                    ;; keepdims 时为全 1 形状。历史实现还容许 '(1)，保留兼容。
                    (let ((want (if keepdims
                                    (make-list (length (vt-shape tensor))
                                               :initial-element 1)
                                    nil)))
                      (unless (or (equal (vt-shape out) want)
                                  (equal (vt-shape out) '(1)))
                        (%vt-out-error "vt-nanmedian"
                                       ":out 形状 ~a 与全局归约结果 ~a 不兼容"
                                       (vt-shape out) want))
                      (unless (eq (vt-dtype out) :float64)
                        (%vt-out-error "vt-nanmedian"
                                       ":out dtype ~a 与结果 dtype FLOAT64 不匹配"
                                       (vt-dtype out)))
                      (unless (vt-out-writable-p out)
                        (%vt-out-error "vt-nanmedian"
                                       ":out 是只读的广播视图（存在 dim>1 且 stride=0 的轴）")))
                    (vt-fill out result)
                    out)
                  ;; 缺省返回值：keepdims 时必须是**全 1 形状**（秩不变）。
                  ;; 原实现这里恒为 (make-vt nil …) —— 于是
                  ;; (vt-nanmedian a :keepdims t) 返回 0 维，而同族的
                  ;; vt-median 返回 (1 1)，同一个 keepdims 参数两个函数给出
                  ;; 两种形状，且与 numpy.nanmedian 不符。
                  (make-vt (if keepdims
                               (make-list rank :initial-element 1)
                               nil)
                           result :dtype :float64))))
          (let* ((ax (vt-normalize-axis axis rank))
                 (ax-size (nth ax in-shape))
                 (ax-stride (nth ax in-strides))
                 (out-shape (if keepdims
                                (loop for d in in-shape for i from 0
                                      collect (if (= i ax) 1 d))
                                (loop for d in in-shape for i from 0
                                      unless (= i ax) collect d)))
                 (res (vt-zeros out-shape :dtype :float64))
                 (res-data (vt-data res)) (res-offset (vt-offset res))
                 (out-rank (length out-shape))
                 (out-dims (coerce out-shape 'simple-vector))
                 (out-strs (coerce (vt-strides res) 'simple-vector))
                 (in-map (if keepdims
                             (let ((m (make-array rank :element-type 'fixnum)))
                               (dotimes (i rank)
                                 (setf (aref m i) i))
                               m)
                             (let ((m (make-array (1- rank)
                                                  :element-type 'fixnum))
                                   (k 0))
                               (loop for i from 0 below rank unless (= i ax)
                                     do (setf (aref m k) i) (incf k))
                               m)))
                 (in-strs (coerce (loop for i below out-rank
                                        collect (nth (aref in-map i) in-strides))
                                  'simple-vector)))
            (labels ((compute (depth in-ptr out-ptr)
                       (if (= depth out-rank)
                           (let ((vals '()))
                             (loop for i from 0 below ax-size
                                   for ptr = in-ptr then (+ ptr ax-stride)
                                   for v = (aref in-data ptr)
                                   unless (%nan-p v)
                                     do (push (coerce v 'double-float) vals))
                             (setf vals (sort vals #'<))
                             (setf (aref res-data out-ptr)
                                   (cond ((null vals) nan)
                                         ((oddp (length vals))
                                          (nth (floor (length vals) 2) vals))
                                         (t (/ (+ (nth (1- (/ (length vals) 2)) vals)
                                                  (nth (/ (length vals) 2) vals))
                                               2.0d0)))))
                           (let ((dim (svref out-dims depth))
                                 (out-str (svref out-strs depth))
                                 (in-str (svref in-strs depth)))
                             (loop for i from 0 below dim do
                               (compute (1+ depth) in-ptr out-ptr)
                               (incf in-ptr in-str) (incf out-ptr out-str))))))
              (compute 0 in-offset res-offset))
            (if out
                (progn
                  ;; 统一硬契约（§4.2 H2/H3）：形状与 dtype 必须精确匹配
                  (vt-check-out out (vt-shape res) :float64 :op-name "vt-nanmedian")
                  (vt-copy-into out res)
                  out)
                res))))))

;;; ------------------------------------------------------------------
;;; 差分 / 积分 / 相关 / 卷积 / 插值 / 梯度
;;; ------------------------------------------------------------------

(defun vt-diff (vt &key (axis -1) (n 1))
  "沿 AXIS 计算 N 阶离散差分（对标 numpy.diff）。"
  (let ((result (ensure-vt vt)))
    (loop repeat n do
      (let* ((sh (vt-shape result))
             (ax (vt-normalize-axis axis (length sh)))
             (len (nth ax sh)))
        (when (< len 2)
          (return-from vt-diff
            (vt-zeros (append (subseq sh 0 ax) '(0) (subseq sh (1+ ax)))
                      :dtype (vt-dtype result))))
        (setf result (let ((hi (vt-narrow result ax 1 len))
                           (lo (vt-narrow result ax 0 (1- len))))
                       ;; 布尔差分（§17.10）：numpy 的 bool 减法按位回绕，
                       ;; `True-False = 1`、`False-True = -1`，两者落回 bool
                       ;; 都是 True —— 等价于**异或**。实测 np.diff([T,F,T])
                       ;; → [True,True]，np.diff(...,n=2) → [False,False]，
                       ;; 与逐次 XOR 完全一致。而 vt-- 对 bool 是明确拒绝的
                       ;; （§17.3），不在这条分支上特判就只能报错。
                       (if (eq (vt-dtype result) :bool)
                           (vt-logical-xor hi lo)
                           (vt-- hi lo)))))
          finally (return result))))

(declaim (inline %trapz-term))
(defun %trapz-term (l r hh)
  "梯形法则的被积项 0.5*(L+R)*HH。命名成函数是为了让 vt-fast-map 能内联它
   （宏只接受字面算子；传 (lambda ...) 会回退到通用 vt-map）。"
  (* 0.5d0 (+ l r) hh))

(defun vt-trapz (y &key (x nil) (dx 1.0d0) (axis -1))
  "梯形法则数值积分（对标 numpy.trapz）。

   整数/布尔输入按 **:float64** 累加（§17.10）：被积项是 `0.5*(l+r)*h`，
   若结果 dtype 跟着输入走，`(0.5*1)` 写进 :bool 得 0、写进 :int8 得 0，
   于是 `(vt-trapz bool数组)` 静默返回 0（numpy 给 1.0）。"
  (let* ((sh (vt-shape y))
         (ax (vt-normalize-axis axis (length sh)))
         (n (nth ax sh))
         (ydt (vt-dtype y))
         (acc-dt (if (or (eq ydt :bool)
                         (member ydt '(:int8 :int16 :int32 :int64 :uint8 :uint16)))
                     :float64
                     ydt)))
    (when (< n 2)
      (return-from vt-trapz
        (vt-zeros (append (subseq sh 0 ax) (subseq sh (1+ ax))) :dtype acc-dt)))
    (let ((h (if x
                 (vt-diff (ensure-vt x))
                 (make-vt (list (1- n)) dx :dtype acc-dt))))
      (setf h (vt-reshape h (append (make-list ax :initial-element 1) (list (1- n))
                                    (make-list (- (length sh) ax 1) :initial-element 1))))
      (let* ((left (vt-narrow y ax 0 (1- n)))
             (right (vt-narrow y ax 1 n))
             ;; v0.4.8 性能修复：(vt-map (lambda (l r hh) ...) ...) 会走**通用**
             ;; 路径 —— 循环里逐元素 FUNCALL 闭包，且 left/right 是视图、
             ;; h 是带 0 步长的广播视图，通用路径对它们每个元素都要走一遍
             ;; 通用 AREF。1M 元素实测 112420us（numpy.trapezoid 4638us）。
             ;; 换成「命名算子 + vt-fast-map」即可命中第 1 轮建好的
             ;; inline3-strided 快路径（三输入、按输出元素类型特化、支持广播）。
             (integrand (vt-fast-map #'%trapz-term left right h :dtype acc-dt)))
        (vt-sum integrand :axis ax)))))

(defun %normalize-mode-keyword (mode)
  "将 \"full\", :full 归一化为关键字 :full，方便 numpy 用户习惯。"
  (etypecase mode
    (keyword mode)
    (string (intern (string-upcase mode) "KEYWORD"))))

(defun vt-correlate (a v &key (mode :full) (same-anchor :v))
  "1D 互相关。mode 支持关键字(:full/:valid/:same)或字符串。

  ⚠ 默认值与 numpy **不同**（v0.4.2 记录；行为保持不变，以免破坏既有调用方）：
    numpy  np.correlate(a, v)   默认 mode='valid'
    clvt   (vt-correlate a v)   默认 :mode :full
  三种模式的**长度与裁切位置**均按 numpy 的实测规则：`full` 长 n+m-1；
  `valid` 长 |n-m|+1、起点 min(n,m)-1；`same` 长 max(n,m)、起点
  min((m-1)/2, n/2)。SAME-ANCHOR 是内部参数（`vt-convolve` 传 `:a`），
  因为 numpy 的 convolve 用 (n-1)/2 而非 n/2 作第二项的除数。
  需要 numpy 默认行为（:valid）时请显式写 :mode :valid。
  core-test 与 test-all 均以 :full 为约定，故此处只修正文档，不改默认。

  布尔输入（CONVENTIONS §17.10.10）：两侧都是 `:bool` 时结果也是 `:bool`，
  累加按 numpy 的**逻辑与／或**语义（`or_k (a[k] and b[k])`）—— 内部仍按
  数值求和，收尾时 `>0` 真值化，两者逐值等价（count>0 ⇔ 存在一个乘积为真）。
  修复前 bool 输入返回 `:float64` 的**数值和**：`(vt-convolve b b)` 给
  `[1 0 2 2 1 2 1]`，numpy 给 `[T F T T T T T]`。这与上一轮修的
  `matmul`／`dot`／`einsum` 是同一族缺陷（布尔代数被当成数值和），
  当时只扫了矩阵乘法家族，漏了信号处理这两个入口。"
  ;; 秩检查必须在两条 dtype 路径**之前**（§17.10.24）：numpy 的
  ;; convolve/correlate 只接受 1 维，2 维输入报
  ;; `object too deep for desired array`。本库原来对两个参数都做
  ;; VT-FLATTEN，于是一个 (2 3)×(2 2) 的「二维卷积」会静默变成 9 元素的
  ;; 一维卷积、返回长度 9 的一维结果 —— 形状和语义都不是调用方要的，
  ;; 而卷积是 NN 里最容易「以为自己在做二维」的地方。
  (let ((name (if (eq same-anchor :v) "vt-correlate" "vt-convolve")))
    (dolist (pair (list (cons "a" a) (cons "v" v)))
      (when (> (length (vt-shape (ensure-vt (cdr pair)))) 1)
        (error "~a: ~a 必须是 1 维（numpy 同样拒绝多维：object too deep for desired array）"
               name (car pair)))))
  (when (%cx-any-p a v)
    (return-from vt-correlate
      (%cx-op-correlate a v :mode mode :same-anchor same-anchor)))
  (when (null mode) (setf mode :full))
  (let* ((bool-result (and (eq (vt-dtype (ensure-vt a)) :bool)
                           (eq (vt-dtype (ensure-vt v)) :bool)))
         (mode-kw (%normalize-mode-keyword mode))
         (a-flat (vt-contiguous (vt-flatten a)))
         (v-flat (vt-contiguous (vt-flatten v)))
         (n (vt-size a-flat))
         (m (vt-size v-flat))
         (a-data (vt-data a-flat))
         (v-data (vt-data v-flat)))
    ;; 空序列：numpy 的 ValueError 是「a cannot be empty」/「v cannot be
    ;; empty」。本库原先在 m = 0 时把 offset 算成 -1 拿去下标，抛的是
    ;; 「The value -1 is not of type (UNSIGNED-BYTE 44)」—— 既没有前缀，
    ;; 也指不到真正的原因（§17.10.23）。
    (flet ((op-name () (if (eq same-anchor :v) "vt-correlate" "vt-convolve")))
      (when (zerop n) (error "~a: a 不能为空（numpy 同样拒绝）" (op-name)))
      (when (zerop m) (error "~a: v 不能为空（numpy 同样拒绝）" (op-name))))
    ;; ================================================================
    ;; v0.4.8 性能修复：内层点积按元素类型特化
    ;;
    ;; 原实现里 A-DATA / V-DATA 都没有元素类型声明，内层每次
    ;;   (incf sum (* (aref a-data (+ j k)) (aref v-data j)))
    ;; 都要走两次通用 AREF（二维分派 + 边界检查）再装箱相乘。
    ;; 100k×64 的点积是 6.4e6 次迭代，实测 389ms（numpy.correlate 2.5ms，
    ;; 差 157 倍）；vt-convolve 直接复用本函数，故两个函数同时受益。
    ;;
    ;; 只在**两侧元素类型相同且为浮点**时走特化（此时与原实现逐位等价：
    ;; 同样是 <lt>×<lt> 后累加到 double-float）。整型输入仍走原通用路径 ——
    ;; 那里 (incf sum (* i64 i64)) 可能溢出 fixnum 提升为 bignum，
    ;; 特化会改变语义，不值得冒这个风险。
    ;; ================================================================
    (let* ((full-len (+ n m -1))
           (offset (1- m))
           (et-a (array-element-type a-data))
           (et-b (array-element-type v-data)))
      (flet ((fill-full-generic ()
               ;; 原实现的逐 k 版本（整型/混合类型回退）
               (let ((full (make-array full-len :element-type 'double-float)))
                 (loop for k from (- offset) below n for i from 0
                       do (let ((sum 0.0d0))
                            (loop for j from (max 0 (- k)) below (min m (- n k))
                                  do (incf sum (* (aref a-data (+ j k))
                                                  (aref v-data j))))
                            (setf (aref full i) sum)))
                 full)))
        (let ((full
                (macrolet ((fill-full (lt)
                             `(let ((s (the (simple-array ,lt (*)) a-data))
                                    (w (the (simple-array ,lt (*)) v-data))
                                    (full (make-array full-len
                                                      :element-type 'double-float)))
                                (declare (type (simple-array ,lt (*)) s w)
                                         (type (simple-array double-float (*)) full)
                                         (type fixnum n m offset full-len))
                                (loop for k fixnum from (- offset) below n
                                      for i fixnum from 0
                                      do (let ((sum 0.0d0))
                                           (declare (type double-float sum))
                                           (loop for j fixnum
                                                 from (the fixnum (max 0 (- k)))
                                                 below (the fixnum (min m (- n k)))
                                                 do (incf sum (* (aref s (the fixnum (+ j k)))
                                                                 (aref w j))))
                                           (setf (aref full i) sum)))
                                full)))
                  (cond
                    ((and (equal et-a 'double-float) (equal et-b 'double-float))
                     (fill-full double-float))
                    ((and (equal et-a 'single-float) (equal et-b 'single-float))
                     (fill-full single-float))
                    (t (fill-full-generic))))))
          (let ((res (ecase mode-kw
          (:full (%make-vt :data full :shape (list full-len) :strides '(1)
                           :offset 0 :dtype :float64))
          ;; :valid —— 只需两者**完全重叠**的那一段。
          ;;   长度 = |n-m| + 1（numpy 的 max-min+1，本库原来写 (1+ (- n m))，
          ;;   在 n<m 时是负数被 clamp 成 0 —— 短序列配长核直接得到空张量）；
          ;;   起点 = min(n,m) - 1（原来沿用 offset = m-1，只在 n>=m 时正确）。
          (:valid (let* ((len (1+ (abs (- n m))))
                         (start (1- (min n m)))
                         (data (make-array len :element-type 'double-float)))
                    (loop for i from 0 below len do
                      (setf (aref data i) (aref full (+ start i))))
                    (%make-vt :data data :shape (list len) :strides '(1)
                              :offset 0 :dtype :float64)))
          ;; :same —— 长度 max(n,m)，起点让**第二个参数的重心**对齐 a 的中心。
          ;;   原来的 (floor (- full-len out-len) 2) 在 |n-m| 为奇数时朝 0 取整，
          ;;   与 numpy 的「下半区取大」相反（n=2,m=7 时给 full[0..6] 而非 [1..7]）。
          ;;   实测 1..60 共 400 组随机 (n,m) 拟合：start = min((m-1)/2, n/2)。
          (:same (let* ((out-len (max n m))
                        (start (min (floor (1- m) 2)
                                    (floor (if (eq same-anchor :v) n (1- n)) 2)))
                        (data (make-array out-len :element-type 'double-float)))
                   (loop for i from 0 below out-len do
                     (setf (aref data i) (aref full (+ start i))))
                   (%make-vt :data data :shape (list out-len) :strides '(1)
                             :offset 0 :dtype :float64))))))
            (if bool-result (vt-astype res :bool) res)))))))

(defun vt-convolve (a v &key (mode :full))
  "1D 卷积，对标 np.convolve。mode 支持关键字(:full/:valid/:same)或字符串。

  SAME 的裁切位置与 `vt-correlate` **不同**：numpy 的两个入口各自算偏移
  （convolve 用 (n-1)/2，correlate 用 n/2），n 为偶数且核远长于序列时
  两者差一个位置。故此处必须传 `:same-anchor :a`，不能默认复用。"
  (when (%cx-any-p a v)
    (return-from vt-convolve (%cx-op-convolve a v :mode mode)))
  (vt-correlate (vt-contiguous a)
                (vt-contiguous (vt-flip v))
                :mode (%normalize-mode-keyword mode)
                :same-anchor :a))

(defun vt-interp (x xp fp &key (left nil) (right nil))
  "一维线性插值（对标 numpy.interp）。
   在样本点 (xp[i], fp[i]) 上对查询点 x 做线性插值。
   参数：
     x       查询点，任意形状（输出恒展平为 1D）。
     xp      样本点横坐标，1D，**必须严格递增**。
     fp      样本点纵坐标，1D，长度必须等于 xp。
     :left   x < xp[0] 时的返回值，默认 fp[0]。
     :right  x > xp[last] 时的返回值，默认 fp[last]。
   返回：1D float64 张量，长度 = |x|。
   与 numpy 差异：
     · 输出总是 1D（numpy 保留 x 的形状）。
     · 无 period 参数。
     · xp 含 NaN 时行为未定义。
   示例：
     (vt-interp 2.5d0 #(1d0 3d0) #(10d0 30d0))  => [25.0]（float64；输出恒 1D）
     (vt-interp #(0d0 5d0) #(1d0 3d0) #(10d0 30d0) :left -1d0 :right -2d0)
       => #(-1.0d0 -2.0d0)"
  (when (%cx-reject x xp fp)
    (error "vt-interp: 不支持复数输入（numpy 同样拒绝）。见 CONVENTIONS §16.11"))
(with-float-safe
    ;; v0.4.8：%FLAT-OFFSET0 保证 offset=0 —— 主循环用裸 AREF 取数，而
    ;; vt-contiguous 对「已连续」输入是**原样返回**（保留 offset），于是 xp/fp
    ;; 若是切片视图，读到的就是基数组开头的数据（静默错答案）。
    (let* ((xp-vt (%flat-offset0
                   (if (eq (vt-dtype (ensure-vt xp)) :float64)
                       (ensure-vt xp)
                       (vt-astype (ensure-vt xp) :float64))))
           (fp-vt (%flat-offset0
                   (if (eq (vt-dtype (ensure-vt fp)) :float64)
                       (ensure-vt fp)
                       (vt-astype (ensure-vt fp) :float64))))
           (n (vt-size xp-vt)))
      ;; ---- 前置校验 ----
      (when (zerop n)
        (error "vt-interp: xp 不能为空"))
      (unless (= n (vt-size fp-vt))
        (error "vt-interp: xp 长度 ~a ≠ fp 长度 ~a" n (vt-size fp-vt)))
      (loop for i from 1 below n
            when (< (%vt-ref-raw xp-vt i) (%vt-ref-raw xp-vt (1- i)))
              do (error "vt-interp: xp 必须在第 ~a 个位置递增（~a -> ~a 下降）"
                        i (%vt-ref-raw xp-vt (1- i)) (%vt-ref-raw xp-vt i)))
      (let* ((x-vt (vt-contiguous
                    (vt-flatten (ensure-vt x :dtype :float64))))
             (xp-data (vt-data xp-vt))
             (fp-data (vt-data fp-vt))
             (x-data (vt-data x-vt))
             (x-size (vt-size x-vt))
             (out (vt-zeros (list x-size) :dtype :float64))
             (out-data (vt-data out))
             (xp0 (aref xp-data 0))
             (fp0 (aref fp-data 0))
             (xp-end (aref xp-data (1- n)))
             (fp-end (aref fp-data (1- n)))
             (left-val (if left (vt-cast left :float64) fp0))
             (right-val (if right (vt-cast right :float64) fp-end)))
        ;; v0.4.8 性能修复：主循环的 XP-DATA / FP-DATA / X-DATA / OUT-DATA 原先
        ;; 都没有元素类型，(aref ...) 与 (setf (aref ...)) 走通用二维分派 +
        ;; 边界检查；二分每查询约 14 次探测，1M 查询 = 1.4e7 次。实测 639588us
        ;; （numpy.interp 141606us）。因为上面已把三者都归一到 float64，
        ;; 这里只需一路 double-float 声明即可（不需要 8 路展开）。
        (let ((xd (the (simple-array double-float (*)) x-data))
              (xpd (the (simple-array double-float (*)) xp-data))
              (fpd (the (simple-array double-float (*)) fp-data))
              (od (the (simple-array double-float (*)) out-data)))
          (declare (type (simple-array double-float (*)) xd xpd fpd od)
                   (type fixnum x-size n))
          (loop for i fixnum from 0 below x-size
                for xi double-float = (aref xd i) do
                  (setf (aref od i)
                      ;; v0.4.1 修复（差分测试 R3）：numpy 的 left/right 仅在
                      ;; 严格越界时生效；x==xp[0] 应取 fp[0]（插值分支给出
                      ;; 精确 fp0），而非 left。
                      (cond ((< xi xp0) left-val)
                            ((> xi xp-end) right-val)
                            (t (let ((lo 0) (hi (- n 2)))
                                 (loop while (< lo hi) do
                                   (let ((mid (ash (+ lo hi 1) -1)))
                                     (if (<= (aref xpd mid) xi)
                                         (setf lo mid)
                                         (setf hi (1- mid)))))
                                 (let* ((xl (aref xpd lo))
                                        (xr (aref xpd (1+ lo)))
                                        (yl (aref fpd lo))
                                        (yr (aref fpd (1+ lo)))
                                        (denom (- xr xl)))
                                   (if (zerop denom)
                                       yl
                                       (+ yl (* (- yr yl)
                                                (/ (- xi xl) denom))))))))))
          out)))))

(defun vt-gradient (tensor &key (spacing 1.0d0) axis)
  "数值梯度（对标 numpy.gradient）。SPACING 为标量或每轴的间距；AXIS 限定求梯度的轴。"
  (setf tensor (ensure-vt tensor))
  (let* ((shape (vt-shape tensor))
         (rank (length shape))
         (axes (cond ((null axis)
                      (loop for i below rank collect i))
                     ((integerp axis) (list (vt-normalize-axis axis rank)))
                     ((listp axis) (mapcar (lambda (a) (vt-normalize-axis a rank)) axis))
                     (t (error "axis 必须是 nil、整数或整数列表"))))
         (spacings (cond ((numberp spacing) (make-list (length axes) :initial-element spacing))
                         ((listp spacing) spacing)
                         ((vt-p spacing) (list spacing))
                         (t (error "spacing 必须是数字、列表或 1d 张量")))))
    (labels ((slice-specs (ax s e)
               (loop for d from 0 below rank
                     collect (if (= d ax) (list s e) '(:all))))
             (grad-along (ax sp)
               (let ((n (nth ax shape)))
                 ;; 报错必须带前缀：numpy 是「Shape of array too small to
                 ;; calculate a numerical gradient」；无前缀的「轴 0 长度 1
                 ;; 太小」既看不出是谁报的，也没说清「至少要多长」（§17.10.23）。
                 (when (< n 2)
                   (error "vt-gradient: 轴 ~a 长度 ~a 太小，梯度至少需要 2 个点（numpy 同样拒绝）" ax n))
                 (if (numberp sp)
                     (if (= n 2)
                         (let ((edge (vt-/ (vt-- (apply #'vt-slice tensor (slice-specs ax 1 2))
                                                 (apply #'vt-slice tensor (slice-specs ax 0 1)))
                                           sp)))
                           (vt-concatenate ax edge edge))
                         (let ((left (vt-/ (vt-- (apply #'vt-slice tensor (slice-specs ax 1 2))
                                                 (apply #'vt-slice tensor (slice-specs ax 0 1)))
                                           sp))
                               (inner (vt-/ (vt-- (apply #'vt-slice tensor (slice-specs ax 2 n))
                                                  (apply #'vt-slice tensor (slice-specs ax 0 (- n 2))))
                                            (* 2.0d0 sp)))
                               (right (vt-/ (vt-- (apply #'vt-slice tensor (slice-specs ax (1- n) n))
                                                  (apply #'vt-slice tensor (slice-specs ax (- n 2) (1- n))))
                                            sp)))
                           (vt-concatenate ax left inner right)))
                     (let* ((h (ensure-vt sp)) (nh (vt-size h)))
                       (assert (= n nh) (sp) "spacing 数组长度必须与轴一致")
                       (if (= n 2)
                           (let* ((hd (vt-- (vt-slice h '(1 2)) (vt-slice h '(0 1))))
                                  (df (vt-- (apply #'vt-slice tensor (slice-specs ax 1 2))
                                            (apply #'vt-slice tensor (slice-specs ax 0 1))))
                                  (g (vt-/ df hd)))
                             (vt-concatenate ax g g))
                           (let ((hl (vt-- (vt-slice h '(1 2)) (vt-slice h '(0 1))))
                                 (hr (vt-- (vt-slice h (list (1- n) n)) (vt-slice h (list (- n 2) (1- n)))))
                                 (hi (vt-- (vt-slice h (list 2 n)) (vt-slice h (list 0 (- n 2)))))
                                 (dl (vt-- (apply #'vt-slice tensor (slice-specs ax 1 2))
                                           (apply #'vt-slice tensor (slice-specs ax 0 1))))
                                 (dr (vt-- (apply #'vt-slice tensor (slice-specs ax (1- n) n))
                                           (apply #'vt-slice tensor (slice-specs ax (- n 2) (1- n)))))
                                 (di (vt-- (apply #'vt-slice tensor (slice-specs ax 2 n))
                                           (apply #'vt-slice tensor (slice-specs ax 0 (- n 2))))))
                             (vt-concatenate ax (vt-/ dl hl) (vt-/ di hi) (vt-/ dr hr)))))))))
      (let ((results (loop for ax in axes for sp in spacings
                           collect (grad-along ax sp))))
        (if (and (or (null axis) (integerp axis))
                 (null (cdr results)))
            (car results) results)))))


