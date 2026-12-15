;;;; complex.lisp — 复数语义层（本文件的公共算法与工具）
;;;;
;;;; 设计原则（CONVENTIONS §16）：
;;;;
;;;;  1) **物理层零改动**：复数沿用既有 strided view 模型 —— data 是
;;;;     (complex double-float) / (complex single-float) 特化数组，
;;;;     strides/offset 仍以「元素」为单位，实部/虚部 interleaved 存储。
;;;;     于是切片、转置、广播、非连续写入、别名快照全部自动正确。
;;;;
;;;;  2) **分派不在本文件**：公开入口（elementwise / reduce-stats / linalg /
;;;;     extensions3 …）各自用单一 DEFUN 体内的 `(when (%cx-any-p …) …)`
;;;;     分流到复数分支，本文件只提供这些分支共用的算法与工具。
;;;;     为什么不是「本文件事后重定义公开函数」见 CONVENTIONS §16.32。
;;;;
;;;;  3) **未实现即显式报错**：没有复数实现的函数在入口给出确定性错误，
;;;;     绝不静默丢虚部（§16.13）。
;;;;
;;;;  4) **单一语义出口**：所有判定/比较/取模经由 dtype.lisp 的
;;;;     %creal/%cimag/%cabs/%carg/%cisnan/%clt/… 实现，不在各处散写。

(in-package :clvt)

;;; ==================================================================
;;; 0. 分派口径
;;; ==================================================================
;;; 公开函数的复数分支在**归属文件**的单一 DEFUN 体内分流（§16.32），
;;; 本库不存在「同名 DEFUN 再写一遍 + 转发」或 `(setf (symbol-function …))`
;;; 这类覆盖式机制 —— 它们会让「重载单个源文件」静默丢失复数语义。
;;; 想确认现状：`grep -c "setf (symbol-function" src/*.lisp` 应为 0。
;;;
;;; 因此本文件**只放复数算法与工具**，没有公开函数的同名定义。想找某个公开
;;; 函数的复数分派，去它的归属文件（`grep -n "defun vt-<name>" src/`）；
;;; 归属关系见 CONVENTIONS §16.32 与 §16.33.6 的裁决表。

;;; %cx-deep-p / %cx-tensor-p 住在 src/dispatch.lisp —— 它们必须在
;;; elementwise / reduce-stats / linalg **之前**可用，否则那些归属文件无法在
;;; 自己体内分派，只能靠事后覆盖（§16.32）。

;;; ------------------------------------------------------------------
;;; 通用小工具：C 连续落地 / 步长 / fiber 起点
;;; ------------------------------------------------------------------

(defun %cx-strides-vec (shape)
  "C 连续布局的步长向量。"
  (coerce (vt-compute-strides shape) 'simple-vector))

(defun %cx-fiber-starts (shape ax)
  "枚举「沿 AX 的 fiber 起始线性偏移」。

   返回 (values starts stride-ax dim-ax)：
     starts     simple-vector，每个 fiber 的起始偏移（C 连续布局、offset=0）
     stride-ax  沿 AX 前进 1 的线性步长
     dim-ax     AX 轴长度

   实现：C 连续布局下线性下标 k 的 AX 坐标 = (mod (floor k stride-ax) dim-ax)，
   该坐标为 0 即 fiber 起点。O(size) 一次扫描，无 odometer 嵌套。"
  (let* ((strides (%cx-strides-vec shape))
         (ax-stride (svref strides ax))
         (dim-ax (nth ax shape))
         (total (reduce #'* shape :initial-value 1))
         (starts '()))
    (when (plusp total)
      (if (<= dim-ax 0)
          (setf starts '())
          (dotimes (k total)
            (when (zerop (mod (floor k ax-stride) dim-ax))
              (push k starts)))))
    (values (coerce (nreverse starts) 'simple-vector) ax-stride dim-ax)))

;;; ==================================================================
;;; 1. 结果 dtype 规则（§16.5）
;;; ==================================================================

(defun %cx-map1 (fn tensor out dtype op-name)
  "复数一元逐元素映射（通用 strides 路径，支持任意视图）。"
  (let* ((in (ensure-vt tensor))
         (dt (%cx-result-complex-dtype (vt-dtype in) dtype op-name)))
    (vt-map fn in :out out :dtype dt)))

;;; ==================================================================
;;; 2. 复数内核（CL 的复数实现已与 numpy 分支切割逐位一致，§16.10）
;;; ==================================================================
;;; 实测对照（SBCL 2.6.8 vs numpy 2.4.6）：
;;;   (sqrt #C(-4 -0.0)) = #C(0 -2)   ↔ np.sqrt(-4-0j)  = -2j
;;;   (log  #C(-1 -0.0)) = -πi        ↔ np.log(-1-0j)   = -πj
;;;   (atan -0.0 -1.0)   = -π         ↔ np.angle(-1-0j) = -π
;;; 故 sqrt/log/三角/双曲/反函数直接复用 CL，只需补齐极点与非有限值
;;; 的返回约定（CL 在这些点抛条件，numpy 返回 Inf/NaN）。


;;; ==================================================================
;;; 3. 实部 / 虚部 / 共轭 / 幅角 / 模（§16.6）
;;; ==================================================================

;;; ------------------------------------------------------------------
;;; 「复数 → 实数」专用内核（abs / real / imag / angle）
;;;
;;; 为什么不能复用 vt-fast-map：那套特化要求「输入 dtype == 输出 dtype」
;;; （dtype-check），而 abs/real/imag/angle 是 complex→float 的**跨类**映射，
;;; 只能落回 vt-map 的泛型 walker（1M 元素实测 875ms）。这里按元素类型
;;; 直接生成「读复数槽位、写浮点槽位」的循环。
;;;
;;; 优化声明策略（CONVENTIONS §16.14）：
;;;   (speed 3) (safety 1) —— **刻意保留边界检查**。索引来自 offset/size，
;;;   本可证明不越界，但这里是普通函数（不是宏展开的热循环），保留检查的
;;;   实测代价 < 8%，换来「越界/类型错配立刻报错」而不是静默踩内存。
;;;   只有 map-reduce 里那些宏展开的内联循环才用 safety 0（那里索引由
;;;   循环上界逐元素推进，编译器可完全证明）。
;;; ------------------------------------------------------------------


(defun %cx-op-abs (vt &key out dtype)
  "逐元素绝对值 / 复数模。

   实数：整数保持整数 dtype、浮点保精度（对标 numpy.abs）。
   复数（§16.6）：结果**恒为实数** —— complex128 → float64、
   complex64 → float32（对标 numpy：abs 的 dtype 取实部分量类型）。
   与 numpy 的差异：numpy 的 abs 是 SIMD ufunc；本实现对复数走通用
   stride 路径（无 SIMD 特化），语义一致、仅性能不同。

   :out 契约同 vt-+。"
  (let ((in (ensure-vt vt)))
    (%cx-run-to-real #'%cx-abs-run #'%cop-abs in out
    (or dtype (vt-real-dtype-of (vt-dtype in)))
    "VT-ABS")))


(defun vt-conjugate (tensor &key out dtype)
  "vt-conj 的 numpy 全名别名。"
  (vt-conj tensor :out out :dtype dtype))


(defun vt-iscomplexobj (x)
  "判定 X 是否含复数（对标 numpy.iscomplexobj）。"
  (if (%cx-deep-p x) t nil))

(defun vt-isrealobj (x)
  "判定 X 是否不含复数（对标 numpy.isrealobj）。"
  (not (%cx-deep-p x)))

(defun vt-complex (real imag &key dtype)
  "由实部 / 虚部构造复数张量（对标 numpy 的 `re + 1j*im` 惯用式）。

   REAL / IMAG 可为标量、序列或张量，按广播规则组合。
   结果 dtype 缺省 complex128；显式 :dtype 支持 :complex64 / :complex128。

   示例：
     (vt-complex 1.0d0 2.0d0)          ; 0 维，值 #C(1.0d0 2.0d0)
     (vt-complex (vt-arange 3) 0.0d0)  ; (3,) complex128"
  (let ((dt (or dtype :complex128)))
    (unless (vt-complex-dtype-p dt)
      (error "vt-complex: :dtype 必须是复数类型（:complex64/:complex128），收到 ~a" dt))
    (let* ((cmp (vt-complex-real-dtype dt))
           (re (ensure-vt real))
           (im (ensure-vt imag))
           (re (if (eq (vt-dtype re) cmp) re (vt-astype re cmp)))
           (im (if (eq (vt-dtype im) cmp) im (vt-astype im cmp))))
      (vt-map #'complex re im :dtype dt))))

;;; ==================================================================
;;; 4. 幂（§16.10）
;;; ==================================================================


(defun %cx-op-pow (vt power &key out dtype)
  "逐元素幂 VT**POWER（对标 numpy.power）。

   复数（§16.10）：任一侧为复数即按复数幂计算（CL 复指数 expt），
   结果 dtype 按提升规则取向；显式非复数 :dtype 报错。
   幂的极点：0 ** 非正实数指数 → NaN+NaNj（对标 numpy，CL 会抛条件，此处拦截）。
   实数路径完全不变（整数基 + 非负整数指数仍走精确整数幂）。"
  (let ((in (ensure-vt vt)))
    (let* ((pw (if (vt-p power) power (ensure-vt power)))
         ;; 弱标量：c64 ** 2 / c64 ** #C(..) 保持 complex64（NEP 50）
         (promoted (or dtype (%op-final-dtype
                              (list (%scalar-kind vt) (%scalar-kind power))
                              (list (vt-dtype in) (vt-dtype pw)))))
         (dt (if (vt-complex-dtype-p promoted) promoted :complex128))
         (dt (%cx-result-complex-dtype dt (and dtype dtype) "VT-POW")))
    (vt-map (function %cx-pow-2) in pw :out out :dtype dt))))


;;; ==================================================================
;;; 7. 归约内核（sum / prod / max / min）
;;;
;;; 为什么不复用 def-vt-reduce 的内核：那套内核按「存储级 dtype」做编译期
;;; 特化（+kernel-lts+ 只有 4 种实数类型），复数落不进去；硬塞会把
;;; (the (simple-array double-float (*)) …) 套到复数缓冲区上（safety 0 下
;;; 直接段错误）。因此这里写一个**独立、通用、stride 驱动**的复数归约：
;;; 先 vt-contiguous 落地，再按行主序 odometer 遍历（正确性优先，
;;; 连续化只影响性能 —— §1 铁律 1）。
;;; ==================================================================

;;; ------------------------------------------------------------------
;;; 8.1 类型声明驱动的归约内核
;;;
;;; 旧版只有一个「泛型 odometer」：data 是 (simple-array * (*))，每次
;;; (aref data off) 都要走通用数组分派 + 装箱，1M 元素 sum = 92ms
;;; （实数 1ms）。这里按元素类型把缓冲区绑定成
;;; (simple-array (complex double-float) (*))，让 SBCL 直接生成
;;; 「读两个 double、加、写回」的指令序列。
;;;
;;; 声明策略：`(speed 3) (safety 1)` — 保留边界检查。索引由 head/dim/
;;; ax-stride 推出，理论上可证不越界，但这里**刻意不关检查**：这是普通
;;; 函数（非宏展开热循环），检查成本实测 < 5%，而越界/形状算错会立刻
;;; 报错而不是静默踩内存。CONVENTIONS §16.14 记录该分级。
;;; ------------------------------------------------------------------

(defmacro %cx-dispatch (data arr zero &body body)
  "把 DATA 按复数元素类型绑定为 ARR（simple-array）与 ZERO（该精度复数零），
   在 BODY 中执行。调用方保证 DATA 是复数缓冲区。

   **嵌套即同精度**（本宏的关键约定）：BODY 里再写 (%cx-dispatch data2 …)
   时，内层**不再二次分派**，而是被就地改写成「按外层已选定的精度绑定」。
   原因是 717990d 之后出现的编译失败：三缓冲区内核（matmul）展开成 2^3=8
   条分支，其中 6 条精度互不一致（例如把 complex-double 的累加结果写进
   complex-single 缓冲区）。这些分支**运行期永不成立**（上游已保证同精度），
   但编译期它们是实打实的代码：SBCL 推出 `(+ cs cs)` 为 (complex
   double-float)，再撞上目标缓冲区的 (complex single-float) 元素类型断言，
   于是每条死分支都产出一条 WARNING，COMPILE-FILE 返回 failure-p=T，
   ASDF 报 COMPILE-FILE-ERROR —— 整个库编译失败。

   改为「分派一次 + 其余 THE 断言」后：
     · 分支数 2^N → 2，代码量、编译时间、镜像体积同步下降；
     · 不留静态不一致的死代码，WARNING 归零；
     · 精度不一致从「静默读错内存」变成 (safety 1) 下 THE 的即时类型错误。"
  (flet ((bind (ctype zero-form)
           ;; 内层 %CX-DISPATCH 的同精度替身：只绑定，不再 COND。
           `(macrolet ((%cx-dispatch (data2 arr2 zero2 &body body2)
                         `(let ((,arr2 (the (simple-array ,',ctype (*)) ,data2))
                                (,zero2 ,',zero-form))
                            (declare (type (simple-array ,',ctype (*)) ,arr2)
                                     (ignorable ,zero2)
                                     (optimize (speed 3) (safety 1)))
                            ,@body2)))
              ,@body)))
    `(let ((et (array-element-type ,data)))
       (cond ((equal et '(complex double-float))
              (let ((,arr (the (simple-array (complex double-float) (*)) ,data))
                    (,zero (complex 0.0d0 0.0d0)))
                (declare (type (simple-array (complex double-float) (*)) ,arr)
                         ;; ZERO 只在部分内核里用到；标 IGNORABLE 而不是要求
                         ;; 调用点写 (declare (ignore zero)) —— 后者在内层
                         ;; MACROLET 里是「外层变量」的 ignore，SBCL 既报
                         ;; 「IGNORE declaration for a variable from outer
                         ;; scope」又拦不住「defined but never used」，
                         ;; 实测这两类合起来占全库 STYLE-WARNING 的一半。
                         (ignorable ,zero)
                         (optimize (speed 3) (safety 1)))
                ,(bind '(complex double-float) '(complex 0.0d0 0.0d0))))
             ((equal et '(complex single-float))
              (let ((,arr (the (simple-array (complex single-float) (*)) ,data))
                    (,zero (complex 0.0s0 0.0s0)))
                (declare (type (simple-array (complex single-float) (*)) ,arr)
                         (ignorable ,zero)
                         (optimize (speed 3) (safety 1)))
                ,(bind '(complex single-float) '(complex 0.0s0 0.0s0))))
             (t (error "%cx-dispatch: 非复数缓冲区 ~a" et))))))

(defun %cx-fiber-geom (shape ax)
  "C 连续布局下沿 AX 的几何量：返回 (values head dim-ax ax-stride)：
   共 HEAD 条 fiber，每条长 DIM-AX，相邻元素线性距离 AX-STRIDE。"
  (let* ((dims (coerce shape 'simple-vector))
         (rank (length dims))
         (ax-stride 1)
         (head 1))
    (declare (type fixnum ax-stride head))
    (loop for d of-type fixnum from (1+ ax) below rank
          do (setf ax-stride (the fixnum (* ax-stride (the fixnum (svref dims d))))))
    (loop for d of-type fixnum from 0 below ax
          do (setf head (the fixnum (* head (the fixnum (svref dims d))))))
    (values head (the fixnum (svref dims ax)) ax-stride)))

(defmacro %def-cx-reducer (name step &key (init-form :zero))
  "生成归约内核 NAME(DATA SHAPE AX)：AX=NIL 走全局单循环，否则走 fiber 循环。

   STEP 是含 ACC 与 V 两个自由符号的模板（如 (+ acc v)），宏把 V 替换成
   具体取元素形式。INIT-FORM：
     :zero（缺省）→ 该精度的复数零；
     具体表达式    → 原样使用（如 prod 的 (+ zero 1)）；
     NIL          → 字面 nil，表示「首元素播种」（max/min 必须如此）。"
  (let ((init-code (if (eq init-form :zero) 'zero init-form)))
    (flet ((step-at (v) (subst v 'v step)))
      `(defun ,name (data shape ax)
         (%cx-dispatch data d zero
           (let ((init ,init-code))
             (if (null ax)
                 (let ((acc init)
                       (n (the fixnum (length d))))
                   (declare (type fixnum n))
                   (dotimes (i n)
                     (declare (type fixnum i))
                     (setf acc ,(step-at '(aref d i))))
                   (vector acc))
                 (multiple-value-bind (head dim ax-stride)
                     (%cx-fiber-geom shape ax)
                   (declare (type fixnum head dim ax-stride))
                   (let ((res (make-array (the fixnum (* head ax-stride)))))
                     (dotimes (h head)
                       (declare (type fixnum h))
                       (let* ((hb (the fixnum (* h dim ax-stride)))
                              (row (the fixnum (* h ax-stride))))
                         (declare (type fixnum hb row))
                         (dotimes (ti ax-stride)
                           (declare (type fixnum ti))
                           (let ((acc init)
                                 (p (the fixnum (+ hb ti))))
                             (declare (type fixnum p))
                             (dotimes (j dim)
                               (declare (type fixnum j))
                               (setf acc ,(step-at '(aref d p)))
                               (incf p ax-stride))
                             (setf (aref res (the fixnum (+ row ti))) acc)))))
                     res)))))))))

(%def-cx-reducer %cx-reduce-sum (+ acc v))
(%def-cx-reducer %cx-reduce-prod (* acc v) :init-form (+ zero 1))
;;; ---- 极值归约：按精度各生成一份，累加器**必须带类型声明** ----
;;;
;;; 为什么不能复用 %DEF-CX-REDUCER：那条路把累加器写成
;;; `(let ((acc (aref d 0))) … (vector acc))`，而 `(vector acc)` 接受任意类型，
;;; 加上 %COP-MAX 的**派生返回类型是 T**（形参无声明 → 返回 a 或 b → T），
;;; SBCL 会把 ACC 放宽成 T —— 于是每次 %COP-MAX 都在装箱/解包复数：
;;; 1M 元素实测 41ms，补上 `(type (complex double-float) acc)` 后 3ms。
;;; 内联逐元素算子（%inline2-loop）没有这个问题：实参是已知类型的 aref，
;;; 展开后按上下文重新推导类型，不会被函数的派生类型拖累。
;;; 逐元素 vs 归约的这条差异，是「同一内核在两处快慢差 13 倍」的全部原因。
(defmacro %def-cx-extremum-kernel (name ctype cmp)
  "生成单一精度的极值归约内核 NAME(DATA SHAPE AX)（CMP 为 %COP-MAX/%COP-MIN）。
   空归约区返回 (vector nil)，与调用方的契约一致。"
  `(defun ,name (data shape ax)
     (let ((d (the (simple-array ,ctype (*)) data)))
       (declare (type (simple-array ,ctype (*)) d)
                (optimize (speed 3) (safety 1)))
       (if (null ax)
           (let ((n (the fixnum (length d))))
             (declare (type fixnum n))
             (if (zerop n)
                 (vector nil)
                 (let ((acc (aref d 0)))
                   (declare (type ,ctype acc))
                   (dotimes (i (the fixnum (1- n)))
                     (declare (type fixnum i))
                     (setf acc (,cmp acc (aref d (1+ i)))))
                   (vector acc))))
           (multiple-value-bind (head dim ax-stride) (%cx-fiber-geom shape ax)
             (declare (type fixnum head dim ax-stride))
             (let ((res (make-array (the fixnum (* head ax-stride)))))
               (dotimes (h head)
                 (declare (type fixnum h))
                 (let* ((hb (the fixnum (* h dim ax-stride)))
                        (row (the fixnum (* h ax-stride))))
                   (declare (type fixnum hb row))
                   (dotimes (ti ax-stride)
                     (declare (type fixnum ti))
                     (let ((p (the fixnum (+ hb ti))))
                       (declare (type fixnum p))
                       (if (zerop dim)
                           (setf (aref res (the fixnum (+ row ti))) nil)
                           (let ((acc (aref d p)))
                             (declare (type ,ctype acc))
                             (dotimes (j (the fixnum (1- dim)))
                               (declare (type fixnum j))
                               (incf p ax-stride)
                               (setf acc (,cmp acc (aref d p))))
                             (setf (aref res (the fixnum (+ row ti))) acc)))))))
               res))))))

(%def-cx-extremum-kernel %cx-reduce-max-d (complex double-float) %cop-max)
(%def-cx-extremum-kernel %cx-reduce-max-s (complex single-float) %cop-max)
(%def-cx-extremum-kernel %cx-reduce-min-d (complex double-float) %cop-min)
(%def-cx-extremum-kernel %cx-reduce-min-s (complex single-float) %cop-min)

(defun %cx-reduce-max (data shape ax)
  (let ((et (array-element-type data)))
    (cond ((equal et '(complex double-float)) (%cx-reduce-max-d data shape ax))
          ((equal et '(complex single-float)) (%cx-reduce-max-s data shape ax))
          (t (error "%cx-reduce-max: 非复数缓冲区 ~a" et)))))

(defun %cx-reduce-min (data shape ax)
  (let ((et (array-element-type data)))
    (cond ((equal et '(complex double-float)) (%cx-reduce-min-d data shape ax))
          ((equal et '(complex single-float)) (%cx-reduce-min-s data shape ax))
          (t (error "%cx-reduce-min: 非复数缓冲区 ~a" et)))))

(defun %cx-arg-reduce-run (data shape ax op)
  "argmax/argmin 的连续内核。返回 fixnum 向量。
   OP ∈ :argmax :argmin。AX=NIL 表示展平（结果为单元素向量）。"
  (%cx-dispatch data d zero
    (flet ((better (acc v)
             (cond ((null acc) t)
                   ((%cx-nan-p acc) nil)
                   ((%cx-nan-p v) t)
                   ((eq op :argmax) (%clt acc v))
                   (t (%cgt acc v)))))
      (if (null ax)
          (let ((n (the fixnum (length d)))
                (acc nil)
                (best 0))
            (declare (type fixnum n best))
            (dotimes (i n)
              (declare (type fixnum i))
              (let ((v (aref d i)))
                (when (better acc v) (setf acc v best i))))
            (vector best))
          (multiple-value-bind (head dim ax-stride) (%cx-fiber-geom shape ax)
            (declare (type fixnum head dim ax-stride))
            (let ((res (make-array (the fixnum (* head ax-stride)) :element-type 'fixnum)))
              (declare (type (simple-array fixnum (*)) res))
              (dotimes (h head)
                (declare (type fixnum h))
                (let ((hb (the fixnum (* h dim ax-stride))))
                  (declare (type fixnum hb))
                  (dotimes (ti ax-stride)
                    (declare (type fixnum ti))
                    (let ((acc nil)
                          (best 0)
                          (p (the fixnum (+ hb ti))))
                      (declare (type fixnum best p))
                      (dotimes (j dim)
                        (declare (type fixnum j))
                        (let ((v (aref d p)))
                          (when (better acc v) (setf acc v best j))))
                      (setf (aref res (the fixnum (+ (the fixnum (* h ax-stride)) ti)))
                            best)))))
              res))))))

(defun %cx-reduce-values (data shape axes op)
  "在连续 DATA（行主序、offset=0）上沿 AXES 归约，返回 results 向量。

   AXES 为 NIL 表示**归约全部轴**（numpy 的 axis=None 语义）。
   OP ∈ :sum :prod :max :min。空归约区（n-red=0）：sum→0、prod→1；
   max/min → 报错（对标 numpy 的 zero-size 归约错误）。

   选路：全局 / 单轴 → 类型特化连续内核；多轴 → 通用 odometer 兜底
   （语义完全一致，多轴归约属罕见路径）。"
  (let* ((rank (length shape))
         (axes* (sort (if axes (copy-list axes) (loop for d below rank collect d)) #'<))
         (non-axes (loop for d from 0 below rank unless (member d axes*) collect d))
         (n-red (reduce #'* (mapcar (lambda (d) (nth d shape)) axes*) :initial-value 1))
         (n-out (reduce #'* (mapcar (lambda (d) (nth d shape)) non-axes)
                        :initial-value 1)))
    (when (and (zerop n-red) (member op '(:max :min)) (plusp n-out))
      (error "zero-size array to reduction operation ~(~a~) which has no identity" op))
    (cond
      ((or (null axes) (= 1 (length axes*)))
       (let ((ax (when axes (car axes*))))
         (case op
           (:sum (%cx-reduce-sum data shape ax))
           (:prod (%cx-reduce-prod data shape ax))
           (:max (%cx-reduce-max data shape ax))
           (:min (%cx-reduce-min data shape ax)))))
      (t (%cx-reduce-values-generic data shape axes op)))))

(defun %cx-reduce-values-generic (data shape axes op)
  "多轴归约的通用 odometer 实现（语义基准；复数多轴归约的正确性兜底）。"
  (let* ((rank (length shape))
         (strides (%cx-strides-vec shape))
         (axes* (sort (copy-list axes) #'<))
         (non-axes (loop for d from 0 below rank unless (member d axes*) collect d))
         (out-shape (loop for d in non-axes collect (nth d shape)))
         (red-dims (loop for d in axes* collect (nth d shape)))
         (red-strides (loop for d in axes* collect (svref strides d)))
         (n-red (reduce #'* red-dims :initial-value 1))
         (n-out (reduce #'* out-shape :initial-value 1))
         (results (make-array (max n-out 1)))
         (red-idx (make-array (max 1 (length axes*)) :element-type 'fixnum
                                                     :initial-element 0))
         (non-idx (make-array (max 1 (length non-axes)) :element-type 'fixnum
                                                     :initial-element 0)))
    (declare (type fixnum n-red n-out)
             (type (simple-array fixnum (*)) red-idx non-idx))
    (dotimes (k n-out)
      (let ((base 0))
        (loop for j of-type fixnum from 0 below (length non-axes)
              do (incf base (the fixnum (* (aref non-idx j)
                                           (svref strides (nth j non-axes))))))
        (fill red-idx 0)
        (let ((acc (case op (:sum 0) (:prod 1) (t nil))))
          (dotimes (j n-red)
            (let ((off base))
              (loop for a of-type fixnum from 0 below (length axes*)
                    do (incf off (the fixnum (* (aref red-idx a)
                                                (nth a red-strides)))))
              (let ((v (aref data off)))
                (case op
                  (:sum (setf acc (+ acc v)))
                  (:prod (setf acc (* acc v)))
                  (:max (setf acc (if (null acc) v (%cop-max acc v))))
                  (:min (setf acc (if (null acc) v (%cop-min acc v)))))))
            (let ((d (1- (length axes*))))
              (loop
                (when (< d 0) (return))
                (incf (aref red-idx d))
                (when (< (aref red-idx d) (the fixnum (nth d red-dims))) (return))
                (setf (aref red-idx d) 0)
                (decf d))))
          (setf (aref results k)
                (if (null acc) (case op (:sum 0) (:prod 1) (t 0)) acc))))
      (let ((d (1- (length non-axes))))
        (loop
          (when (< d 0) (return))
          (incf (aref non-idx d))
          (when (< (aref non-idx d) (the fixnum (nth d out-shape))) (return))
          (setf (aref non-idx d) 0)
          (decf d))))
    results))

(defun %cx-keepdims-shape (in-shape axes keepdims)
  "按 keepdims 计算归约结果形状。"
  (if (null axes)
      (if keepdims (make-list (length in-shape) :initial-element 1) nil)
      (if keepdims
          (loop for d in in-shape for i from 0
                collect (if (member i axes) 1 d))
          (loop for d in in-shape for i from 0
                unless (member i axes) collect d))))

(defun %cx-write-flat (res values dtype)
  "把 VALUES（行主序）写进 RES（任意 strides，机制 B：offset+strides 驱动）。"
  (let* ((strides (coerce (vt-strides res) 'simple-vector))
         (dims (coerce (vt-shape res) 'simple-vector))
         (rank (length dims))
         (idx (make-array (max 1 rank) :element-type 'fixnum :initial-element 0))
         (data (vt-data res))
         (n (length values)))
    (declare (type (simple-array fixnum (*)) idx))
    (dotimes (k n)
      (let ((off (vt-offset res)))
        (loop for d of-type fixnum from 0 below rank
              do (incf off (the fixnum (* (aref idx d) (svref strides d)))))
        (setf (aref data off) (vt-cast (aref values k) dtype)))
      (let ((d (1- rank)))
        (loop
          (when (< d 0) (return))
          (incf (aref idx d))
          (when (< (aref idx d) (the fixnum (svref dims d))) (return))
          (setf (aref idx d) 0)
          (decf d))))
    res))

(defun %cx-reduce (name tensor axis keepdims dtype out op)
  "复数归约公共外壳：轴规范化 + 结果 dtype + :out 硬契约 + keepdims。"
  (with-float-safe
   (let* ((in (ensure-vt tensor))
          (in-shape (vt-shape in))
          (rank (length in-shape))
          (axes (vt-normalize-axes axis rank))
          (flat (%cx-flat in))
          (res-dtype (or dtype (vt-dtype in)))
          (out-shape (%cx-keepdims-shape in-shape axes keepdims))
          (res (if out
                   (vt-check-out out out-shape res-dtype :op-name name)
                   (make-vt out-shape 0 :dtype res-dtype)))
          (values (%cx-reduce-values (vt-data flat) in-shape axes op)))
     (%cx-write-flat res values res-dtype))))

;;; argmax / argmin（单轴或展平；多轴与 numpy 一样不支持）---------------

(defun %cx-arg-reduce (name tensor axis keepdims out op)
  "复数 argmax/argmin。返回 :int64 下标张量。

   性能：连续数据走 %CX-ARG-REDUCE-RUN 的类型特化循环（原来用泛型
   aref + 每元素 2 次带屏蔽的 %CISNAN，1M 元素 912ms）。"
  (with-float-safe
    (let* ((in (ensure-vt tensor))
           (in-shape (vt-shape in))
           (rank (length in-shape))
           (flat (%cx-flat in))
           (axes (vt-normalize-axes axis rank)))
      (when (cdr axes)
        (error "~a: 不支持多轴（对标 numpy：arg 归约只接受单个整数 axis）" name))
      (when (zerop (vt-size flat))
        (error "attempt to get ~(~a~) of an empty sequence" name))
      (let* ((ax (car axes))
             (out-shape (%cx-keepdims-shape in-shape axes keepdims))
             (res (if out (vt-check-out out out-shape :int64 :op-name name)
                      (make-vt out-shape 0 :dtype :int64)))
             (vals (%cx-arg-reduce-run (vt-data flat) in-shape ax op)))
        (%cx-write-flat res vals :int64)))))

;;; ==================================================================
;;; 8. 统计量（mean / var / std / average）
;;; ==================================================================

(defun %cx-op-mean (tensor &key axis keepdims dtype out)
  "沿 AXIS 求均值（对标 numpy.mean）。

   复数（§16.7）：求和后除以计数，**结果保持复数 dtype**
   （complex64 进 complex64 出）。空归约 → NaN+NaNj（对标 numpy）。
   :out 契约同 vt-sum。"
  (let ((in (ensure-vt tensor)))
    (let* ((rank (length (vt-shape in)))
           (axes (vt-normalize-axes axis rank))
           (cnt (if axes
                    (reduce #'* (mapcar (lambda (a) (nth a (vt-shape in))) axes))
                    (reduce #'* (vt-shape in) :initial-value 1)))
           (dt (or dtype (vt-dtype in))))
      (unless (vt-complex-dtype-p dt)
        (error "vt-mean: 复数输入的 :dtype 必须是复数类型，收到 ~a" dt))
      (if (zerop cnt)
          (let ((shape (%cx-keepdims-shape (vt-shape in) axes keepdims)))
            (let ((r (if out (vt-check-out out shape dt :op-name "VT-MEAN")
                         (make-vt shape (%cx-nan-complex (complex 0.0d0 0.0d0))
                                  :dtype dt))))
              (vt-fill r (%cx-nan-complex (if (eq (vt-complex-real-dtype dt) :float32)
                                              (complex 0.0s0 0.0s0)
                                              (complex 0.0d0 0.0d0))))
              r))
          (let ((sums (%cx-reduce "VT-MEAN" in axis keepdims nil nil :sum))
                (inv (if (eq (vt-complex-real-dtype dt) :float32)
                         (/ 1.0s0 (float cnt 1.0s0))
                         (/ 1.0d0 (float cnt 1.0d0)))))
            (vt-map (lambda (s) (* s inv)) sums :out out :dtype dt))))))

(defun %cx-sumsq-all (flat mr mi)
  "Σ|z-mean|²（**不跳过 NaN**：var 里 NaN 必须传播，含 NaN 时调用方已提前返回）。
   与 numpy 的 `_var` 复数分支一致：`x.real² + x.imag²`，而不是 `abs(z)²`
   —— `abs` 走 hypot，比平方和少一次上溢/下溢风险但多一次开方，且与 numpy
   不逐位一致。"
  (macrolet ((pull (ctype rtype)
               `(let ((d (the (simple-array ,ctype (*)) (vt-data flat)))
                      (off (the fixnum (vt-offset flat)))
                      (n (the fixnum (vt-size flat)))
                      (m0 (coerce mr ',rtype))
                      (m1 (coerce mi ',rtype)))
                  (declare (type (simple-array ,ctype (*)) d)
                           (type fixnum off n)
                           (type ,rtype m0 m1)
                           (optimize (speed 3) (safety 1)))
                  (let ((a (coerce 0 ',rtype)))
                    (declare (type ,rtype a))
                    (dotimes (i n)
                      (let* ((z (aref d (the fixnum (+ off i))))
                             (dr (- (%creal z) m0))
                             (dm (- (%cimag z) m1)))
                        (declare (type ,rtype dr dm))
                        (incf a (+ (* dr dr) (* dm dm)))))
                    a))))
    (let ((et (array-element-type (vt-data flat))))
      (cond ((equal et '(complex double-float)) (pull (complex double-float) double-float))
            ((equal et '(complex single-float)) (pull (complex single-float) single-float))
            (t (error "%cx-sumsq-all: 非复数缓冲区 ~a" et))))))

(defun %cx-var-global (in rdt ddof keepdims out)
  "复数方差的全归约（axis=nil）两趟实现：mean → Σ|z-mean|² → 除以 (n-ddof)。
   与原流水线（mean + sub + abs + square + sum + map 共 6 趟、3 个 16MB 临时）
   语义一致，含 `(max (- n ddof) 1)` 的钳制。"
  (let* ((flat (%cx-flat in))
         (n (the fixnum (vt-size flat)))
         (rt (vt-dtype->lisp-type rdt))
         (shape (if keepdims (make-list (length (vt-shape in)) :initial-element 1) nil))
         (nan (coerce +vt-dfloat-nan+ rt))
         ;; VT-MEAN 在 axis=nil 时返回 0 维张量（不是裸数值），要取出标量
         (mu-raw (vt-mean in))
         (mu (if (vt-p mu-raw) (vt-item mu-raw) mu-raw)))
    (with-float-safe
      (%cx-to-out
       (make-vt shape
                (if (%cx-nan-p mu)
                    nan
                    (let ((ss (%cx-sumsq-all flat (%creal mu) (%cimag mu)))
                          (den (max (- n ddof) 1)))
                      (/ ss (coerce den rt))))
                :dtype rdt)
       out "VT-VAR"))))

(defun %cx-op-var (tensor &key axis keepdims (ddof 0) dtype out)
  "沿 AXIS 求方差（对标 numpy.var）。

   复数（§16.7）：方差 = mean(|x - mean|²)，**结果恒为实数**
   （complex128 → float64、complex64 → float32）——与 numpy 一致。
   注意：不能用 vt-mean(vt-square(x)) 手算（那会得到复数）。
   :out 契约同 vt-sum。"
  (let ((in (ensure-vt tensor)))
    (let* ((rdt (vt-real-dtype-of (vt-dtype in)))
           (dt (or dtype rdt)))
      (when (vt-complex-dtype-p dt)
        (error "vt-var: 复数方差的结果 dtype 必须是实数类型，收到 ~a" dt))
      ;; 全归约走两趟单趟扫描；沿轴版本保持原流水线。
      (when (null axis)
        (return-from %cx-op-var (%cx-var-global in rdt ddof keepdims out)))
      (let* ((rank (length (vt-shape in)))
             (axes (vt-normalize-axes axis rank))
             (n (if axes
                    (reduce #'* (mapcar (lambda (a) (nth a (vt-shape in))) axes))
                    (reduce #'* (vt-shape in) :initial-value 1)))
             (den (max (- n ddof) 1))
             (mu (vt-mean in :axis axis :keepdims t))
             (dev (vt-- in mu))
             (sq (vt-square (vt-abs dev)))
             ;; SQ 是实数张量（abs/square 的结果），直接走 vt-sum 的实数分支。
             ;; 原先经 (%cx-orig 'vt-sum) 取「原实现」—— 那是覆盖式架构才需要的，
             ;; 现在 vt-sum 自己就是单一 DEFUN，分派判据看到实数即原路返回。
             (ss (vt-sum sq :axis axis :keepdims keepdims :dtype dt))
             (inv (if (eq dt :float32)
                      (/ 1.0s0 (float den 1.0s0))
                      (/ 1.0d0 (float den 1.0d0)))))
        (vt-map (lambda (s) (* s inv)) ss :out out :dtype dt)))))

(defun %cx-op-std (tensor &key axis keepdims (ddof 0) dtype out)
  "沿 AXIS 求标准差（对标 numpy.std）。复数 → 实数结果（同 vt-var）。"
  (let ((in (ensure-vt tensor)))
    (let* ((dt (or dtype (vt-real-dtype-of (vt-dtype in))))
           (v (vt-var in :axis axis :keepdims keepdims :ddof ddof :dtype dt)))
      (vt-sqrt v :out out :dtype dt))))

(defun %cx-op-round (tensor &key (divisor 1) out dtype)
  "逐元素四舍五入（对标 numpy.round）。

   复数（§16.5）：**两个分量各自**按「最近偶数」取整（numpy 的 round 对复数
   即分量取整），dtype 保持复数。`:divisor` 只接受**实数**（复数除数无定义，
   报错）；语义为 `round(分量/divisor)*divisor`，与实数路径一致。
   NaN / ±Inf 原样传播。  :out 契约同 vt-+。"
(let* ((in (ensure-vt tensor))
       ;; 用已 ENSURE-VT 的 IN 取 dtype（接受 list 入参）；LET* 保证 DT 依赖的 IN 已绑定。
       (dt (or dtype (vt-dtype in))))
  (when (complexp divisor)
    (error "vt-round: 复数路径的 :divisor 必须是实数（CONVENTIONS §16.5）"))
  (let ((d (abs divisor)))
    (vt-map (lambda (z)
              (if (or (%cx-nan-p z) (%cx-inf-p z))
                  z
                  (let ((re (realpart z)) (im (imagpart z)))
                    (complex (* (round (/ re d)) d)
                             (* (round (/ im d)) d)))))
            in :out out :dtype dt))))


;;; ==================================================================
;;; 9. 扫描（cumsum / cumprod）
;;; ==================================================================

(defun %cx-scan (tensor axis op out dtype op-name)
  "沿 AXIS（nil=展平）的前缀扫描，op ∈ :sum :prod。

   类型特化：原来对 (simple-array * (*)) 做泛型 aref + 每元素 vt-cast
   （1M 元素 cumsum = 288ms）。现在按元素类型绑定成 simple-array，
   内核直接读写复数槽位；写回用一次 vt-copy-into（非连续 out 才发生）。"
  (with-float-safe
    (let* ((in (ensure-vt tensor))
           (rank (length (vt-shape in)))
           (flat (%cx-flat in))
           (data (vt-data flat))
           (shape (vt-shape flat))
           (dt (or dtype (vt-dtype in)))
           ;; AXIS=NIL 时 numpy 语义是「先展平再累积」，结果必须是 1-D；
           ;; v1.2 修复：此前沿用 (vt-shape in)，对 2-D 输入会返回同形结果
           ;; （数值仍是展平顺序的前缀和，但形状错了 → 与 numpy 不兼容）。
           (out-shape (if axis (vt-shape in) (list (vt-size in))))
           (res (if out (vt-check-out out out-shape dt :op-name op-name)
                    (make-vt out-shape 0 :dtype dt)))
           (res-flat (%cx-flat res))
           (ax (if axis (vt-normalize-axis axis rank) nil))
           (same-type (eq (array-element-type data)
                          (array-element-type (vt-data res-flat)))))
      (if same-type
          (progn
            (%cx-scan-run data (vt-data res-flat) shape ax op)
            (unless (eq res-flat res) (vt-copy-into res res-flat)))
          ;; dtype 不同（用户显式要 c64/f64 另一精度）：通用回退
          (let ((rdata (vt-data res-flat)))
            (if (null ax)
                (let ((n (the fixnum (vt-size flat))))
                  (declare (type fixnum n))
                  (when (plusp n)
                    (let ((acc (aref data 0)))
                      (setf (aref rdata 0) (vt-cast acc dt))
                      (dotimes (i (the fixnum (1- n)))
                        (declare (type fixnum i))
                        (let ((p (the fixnum (1+ i))))
                          (declare (type fixnum p))
                          (setf acc (if (eq op :sum)
                                        (+ acc (aref data p))
                                        (* acc (aref data p))))
                          (setf (aref rdata p) (vt-cast acc dt)))))))
                (multiple-value-bind (starts ax-stride dim-ax)
                    (%cx-fiber-starts shape ax)
                  (loop for st across starts
                        do (when (plusp dim-ax)
                             (let ((acc (aref data st))
                                   (p (the fixnum st)))
                               (declare (type fixnum p))
                               (setf (aref rdata p) (vt-cast acc dt))
                               (dotimes (j (the fixnum (1- dim-ax)))
                                 (incf p ax-stride)
                                 (setf acc (if (eq op :sum)
                                               (+ acc (aref data p))
                                               (* acc (aref data p))))
                                 (setf (aref rdata p) (vt-cast acc dt))))))))
            (unless (eq res-flat res) (vt-copy-into res res-flat))))
      res)))

(defun %cx-scan-run (src dst shape ax op)
  "类型特化的前缀扫描：SRC/DST 元素类型一致（complex64 或 complex128）。

   语义（对标 numpy 的 accumulate）：**每条 fiber 的首元素直接拷贝**，从第二个
   元素起才做 OP。别图省事从单位元起算 —— 会引入两处静默差异：
     · cumsum：`0 + (-0.0)` 得 `+0.0`，把输入的 -0.0 洗成正零
       （numpy.cumsum([-0.]) = [-0.]）；
     · cumprod：`1 * (inf+0i)` 走复数乘法公式 `(1·inf − 0·0, 1·0 + 0·inf)`
       = `inf+nan i`，凭空多出一个虚部 NaN，且该 NaN 会污染后续全部元素
       （numpy.cumprod([inf+0j, 2+0j]) = [inf+0j, inf+nanj]，首元素是干净的）。
   注意这与**归约**方向相反：numpy 的 sum/prod 确实从单位元起算
   （np.prod([inf+0j]) = inf+nanj），那条路径在 %CX-REDUCE 里，不要一起改。"
  (%cx-dispatch src s zero
    (%cx-dispatch dst d zero2
      (if (null ax)
          (let ((n (the fixnum (length s))))
            (declare (type fixnum n))
            (when (plusp n)
              ;; 首元素直拷（理由见函数注释），从第二个起才累加
              (let ((acc (aref s 0)))
                (setf (aref d 0) acc)
                (dotimes (i (the fixnum (1- n)))
                  (declare (type fixnum i))
                  (let ((p (the fixnum (1+ i))))
                    (declare (type fixnum p))
                    (setf acc (if (eq op :sum)
                                  (+ acc (aref s p))
                                  (* acc (aref s p))))
                    (setf (aref d p) acc))))))
          (multiple-value-bind (head dim ax-stride) (%cx-fiber-geom shape ax)
            (declare (type fixnum head dim ax-stride))
            (dotimes (h head)
              (declare (type fixnum h))
              ;; H 个「前导块」，每块 DIM*AX-STRIDE 个元素（前导维已全展开）
              (let ((hb (the fixnum (* h dim ax-stride))))
                (declare (type fixnum hb))
                ;; ⚠ 必须再遍历 AX 轴之后的 AX-STRIDE 个位置 —— 它们是**另外
                ;; AX-STRIDE 条**互不相交的 fiber（如 axis=0 的其余各列）。
                ;; v0.5.x 修复：原实现少了这一层，axis < rank-1 时只算了第一条
                ;; fiber，其余位置保持 make-vt 的 0 → 静默错值（§16.29）。
                ;; 归约内核（%def-cx-reducer / nanarg / sort-axis / nanmedian）
                ;; 一直是对的，它们都有这层 TI 循环，只有扫描内核漏了。
                (dotimes (ti ax-stride)
                  (declare (type fixnum ti))
                  (let ((p (the fixnum (+ hb ti))))
                    (declare (type fixnum p))
                    (when (plusp dim)
                      ;; 首元素直拷（理由见函数注释），此后沿轴累加
                      (let ((acc (aref s p)))
                        (setf (aref d p) acc)
                        (incf p ax-stride)
                        (dotimes (j (the fixnum (1- dim)))
                          (setf acc (if (eq op :sum)
                                        (+ acc (aref s p))
                                        (* acc (aref s p))))
                          (setf (aref d p) acc)
                          (incf p ax-stride)))))))))))))

(defun %cx-op-cumsum (tensor &key axis dtype out)
  "沿 AXIS 的累积和（对标 numpy.cumsum）。AXIS=NIL 展平扫描。
   复数保持复数 dtype。:out 契约同 vt-+。"
(%cx-scan tensor axis :sum out dtype "VT-CUMSUM"))


(defun %cx-op-cumprod (tensor &key axis dtype out)
  "沿 AXIS 的累积积（对标 numpy.cumprod）。复数保持复数 dtype。"
(%cx-scan tensor axis :prod out dtype "VT-CUMPROD"))


;;; ==================================================================
;;; 10. 排序 / argsort / 中位数（字典序 + NaN 末尾，§16.8）
;;; ==================================================================

(declaim (inline %cx-sort-less))

(defun %cx-sort-less (a b)
  "复数排序比较：NaN 一律排末尾；其余按字典序（实部 → 虚部）。"
  (cond ((%cx-nan-p a) nil)
        ((%cx-nan-p b) t)
        (t (%clt a b))))

(defun %cx-sort-axis (tensor axis &key index)
  "沿 AXIS 排序（INDEX 为真时返回下标）。返回新的 C 连续张量。
   AXIS=NIL 时展平（与 clvt 既有 vt-sort :axis nil 语义一致）。

   外层统一屏蔽浮点陷阱：比较器 %CX-SORT-LESS 用的是**免屏蔽**快判
   （%CX-NAN-P），必须由调用方保证陷阱已屏蔽，否则 NaN 参与比较会抛
   FLOATING-POINT-INVALID-OPERATION（complex-test 的 sort-nan 用例即此）。"
  (with-float-safe
    (%cx-sort-axis-inner tensor axis :index index)))

(defmacro %def-cx-fiber-sorter (name lt)
  "生成原地升序排序内核 NAME(V BASE N AUX)：V/AUX 同类型，升序 = 字典序 + NaN 末尾。

   相比旧实现（每元素 cons 一个 (值 . 下标) 再 STABLE-SORT）：
   零 cons、零 funcall —— 比较器 %CX-SORT-LESS 直接内联进归并循环，
   1M 元素实测 1292ms → 见 test/complex-bench.lisp。"
  `(defun ,name (v base n aux)
     (declare (type (simple-array ,lt (*)) v aux)
              (type fixnum base n)
              (optimize (speed 3) (safety 1)))
     (cond
       ((<= n 1) nil)
       ;; 小 fiber：插入排序（免 scratch 开销）
       ((<= n 16)
        (loop for ii fixnum from 1 below n do
          (let ((x (aref v (+ base ii)))
                (j (1- ii)))
            (declare (type fixnum j))
            (loop while (and (>= j 0)
                             (%cx-sort-less x (aref v (+ base j))))
                  do (setf (aref v (+ base (1+ j))) (aref v (+ base j)))
                     (decf j))
            (setf (aref v (+ base (1+ j))) x))))
       (t
        ;; 自底向上稳定归并（无递归、顺序访存）。
        ;;
        ;; 双缓冲**乒乓**：每一趟把 SRC 归并进 DST 后交换两者，不再把每段
        ;; 归并结果 REPLACE 回 V。旧写法每段一次 `replace` —— n=1M 时第一趟
        ;; 就有 50 万次两元素拷贝，调用开销完全盖过数据量（实测 1M c128
        ;; 排序 200ms，其中约 100ms 是这 50 万次 `replace`）。
        ;; 乒乓后每趟只多一次「结果落在 AUX 时拷回」，且是整段一次 memcpy。
        (let ((src v)
              (dst aux)
              (w 1))
          (declare (type (simple-array ,lt (*)) src dst)
                   (type fixnum w))
          (loop while (< w n) do
            (let ((lo 0))
              (declare (type fixnum lo))
              (loop while (< lo n) do
                (let* ((mid (min (+ lo w) n))
                       (hi (min (+ lo w w) n))
                       (i lo)
                       (j mid)
                       (k lo))
                  (declare (type fixnum mid hi i j k))
                  (loop while (and (< i mid) (< j hi)) do
                    (if (%cx-sort-less (aref src (+ base j)) (aref src (+ base i)))
                        (progn (setf (aref dst k) (aref src (+ base j))) (incf j))
                        (progn (setf (aref dst k) (aref src (+ base i))) (incf i)))
                    (incf k))
                  (loop while (< i mid) do
                    (setf (aref dst k) (aref src (+ base i))) (incf i) (incf k))
                  (loop while (< j hi) do
                    (setf (aref dst k) (aref src (+ base j))) (incf j) (incf k)))
                (incf lo (* 2 w))))
            (rotatef src dst)
            (setf w (* 2 w)))
          ;; 结果落在 AUX 时整段拷回（一次，不是每段一次）
          (when (eq src aux)
            (replace v aux :start1 base :end1 (+ base n)
                       :start2 0 :end2 n)))))))

(%def-cx-fiber-sorter %cx-sort-fiber-f64 (complex double-float))
(%def-cx-fiber-sorter %cx-sort-fiber-f32 (complex single-float))

(defmacro %def-cx-argsort-kernel (name lt)
  "生成**下标**排序内核 NAME(SRC BASE STRIDE IDX AUX N)：
   把 IDX[0,N) 按 SRC[BASE + IDX[i]*STRIDE] 的字典序（NaN 末尾）稳定升序重排。

   为什么不再用 `(stable-sort idx (lambda (a b) ...))`：那条路每次比较都是
   一次 `funcall` + 两次跨步 `aref`（~50ns/比较），1M 元素约 20M 次比较
   → 实测 1062ms；内核把比较器内联进归并循环，零 cons、零 funcall。
   稳定性由插入排序 / 自底向上归并共同保证（两者都是稳定排序）。"
  `(defun ,name (src base stride idx aux n)
     (declare (type (simple-array ,lt (*)) src)
              (type (simple-array fixnum (*)) idx aux)
              (type fixnum base stride n)
              (optimize (speed 3) (safety 1)))
     (flet ((less (ia ib)
              ;; 比较两个**下标**：取对应元素后走字典序比较（NaN 排末尾）
              (%cx-sort-less (aref src (+ base (the fixnum (* ia stride))))
                             (aref src (+ base (the fixnum (* ib stride)))))))
       (declare (inline less))
       (cond
         ((<= n 1) nil)
         ((<= n 16)
          (loop for ii fixnum from 1 below n do
            (let ((x (aref idx ii))
                  (j (1- ii)))
              (declare (type fixnum j))
              (loop while (and (>= j 0) (less x (aref idx j)))
                    do (setf (aref idx (1+ j)) (aref idx j))
                       (decf j))
              (setf (aref idx (1+ j)) x))))
         (t
          (let ((w 1))
            (declare (type fixnum w))
            (loop while (< w n) do
              (let ((lo 0))
                (declare (type fixnum lo))
                (loop while (< lo n) do
                  (let* ((mid (min (+ lo w) n))
                         (hi (min (+ lo w w) n))
                         (i lo)
                         (j mid)
                         (k lo))
                    (declare (type fixnum mid hi i j k))
                    (loop while (and (< i mid) (< j hi)) do
                      (if (less (aref idx j) (aref idx i))
                          (progn (setf (aref aux k) (aref idx j)) (incf j))
                          (progn (setf (aref aux k) (aref idx i)) (incf i)))
                      (incf k))
                    (loop while (< i mid) do
                      (setf (aref aux k) (aref idx i)) (incf i) (incf k))
                    (loop while (< j hi) do
                      (setf (aref aux k) (aref idx j)) (incf j) (incf k))
                    (replace idx aux :start1 lo :end1 hi :start2 lo :end2 hi))
                  (incf lo (* 2 w))))
              (setf w (* 2 w)))))))))

(%def-cx-argsort-kernel %cx-argsort-f64 (complex double-float))
(%def-cx-argsort-kernel %cx-argsort-f32 (complex single-float))

;;; ------------------------------------------------------------------
;;; 复数排序的基数内核（对标 %CX-SORT-LESS 的字典序 + NaN 末尾语义）
;;;
;;; 键编码：把 complex128 拆成 4 个 32-bit 字 (实部 hi/lo, 虚部 hi/lo)，
;;; 每个字都做与实数排序相同的 IEEE→可比较整数变换；±0 统一到同一键
;;; （稳定排序因此保持 ±0 原序，与 %CLT 语义一致）；任一实/虚分量为 NaN
;;; 时整个键取最大（NaN 稳定压尾）。complex64 只用 2 个字。
;;;
;;; 与实数线同一套「键预计算 + 键/载荷同步搬移」的 LSD 基数排序：
;;; 词典序 (实部→虚部) 直接对应「先按高位字排、再按低位字排」的 8 遍
;;; 16-bit 数字（复数 4 字 × 2 遍）。载荷是下标（argsort），sort 则先
;;; 排下标再按置换 gather（避免每遍搬 16 字节的复数元素）。
;;; ------------------------------------------------------------------

(defconstant +cx-radix-min+ 8192
  "复数线启用基数排序的最小 fiber 长度（8 遍 × 65536 桶的清零要摊得开）。")

(defun %cx-argsort-fiber (src base stride idx aux n)
  "按 SRC 的元素类型分派到下标排序内核（非复数缓冲区不会到这里）。
   IDX/AUX 由调用方按 N 分配，返回时 IDX[0,N) 是排好的下标序列。
   长度 ≥ +CX-RADIX-MIN+ 走基数内核（键预计算 + 键/下标同步搬移），
   更短的 fiber 仍走归并内核（65536 桶清零摊不开）。"
  (let ((et (array-element-type src)))
    (cond ((equal et '(complex double-float))
           (if (>= n +cx-radix-min+)
               (%cx-radix-argsort-128 src base stride idx n)
               (%cx-argsort-f64 src base stride idx aux n)))
          ((equal et '(complex single-float))
           (if (>= n +cx-radix-min+)
               (%cx-radix-argsort-64 src base stride idx n)
               (%cx-argsort-f32 src base stride idx aux n)))
          (t (error "%cx-argsort-fiber: 非复数缓冲区 ~a" et)))))

(declaim (inline %cx-key4-df %cx-key2-sf))

(defun %cx-key4-df (c)
  "complex128 元素 → 4 个 32-bit 排序字 (RH RL IH IL)，升序 = 字典序。"
  (declare (type (complex double-float) c))
  (if (%cx-nan-p c)
      (values #xffffffff #xffffffff #xffffffff #xffffffff)
      (let* ((r (the double-float (realpart c)))
             (im (the double-float (imagpart c)))
             (rb (sb-kernel:double-float-high-bits r))
             (ib (sb-kernel:double-float-high-bits im))
             (rl (sb-kernel:double-float-low-bits r))
             (il (sb-kernel:double-float-low-bits im)))
        (values (if (zerop r) #x80000000
                    (if (< rb 0) (logxor (logand rb #xffffffff) #xffffffff)
                        (logxor rb #x80000000)))
                (if (zerop r) 0 (if (< rb 0) (logxor rl #xffffffff) rl))
                (if (zerop im) #x80000000
                    (if (< ib 0) (logxor (logand ib #xffffffff) #xffffffff)
                        (logxor ib #x80000000)))
                (if (zerop im) 0 (if (< ib 0) (logxor il #xffffffff) il))))))

(defun %cx-key2-sf (c)
  "complex64 元素 → 2 个 32-bit 排序字 (RK IK)，升序 = 字典序。"
  (declare (type (complex single-float) c))
  (if (%cx-nan-p c)
      (values #xffffffff #xffffffff)
      (let* ((r (the single-float (realpart c)))
             (im (the single-float (imagpart c)))
             (rb (sb-kernel:single-float-bits r))
             (ib (sb-kernel:single-float-bits im)))
        (values (if (zerop r) #x80000000
                    (if (< rb 0) (logxor (logand rb #xffffffff) #xffffffff)
                        (logxor rb #x80000000)))
                (if (zerop im) #x80000000
                    (if (< ib 0) (logxor (logand ib #xffffffff) #xffffffff)
                        (logxor ib #x80000000)))))))

(defun %cx-radix-argsort-128 (src base stride idx n)
  "对 IDX[0,N) 按 SRC[BASE + IDX*STRIDE] 的字典序做 8 遍 LSD 基数排序（稳定）。
   IDX 调用前为 0..N-1（或任意），返回时就地有序。"
  (declare (type (simple-array (complex double-float) (*)) src)
           (type (simple-array fixnum (*)) idx)
           (type fixnum base stride n)
           (optimize (speed 3) (safety 1)))
  (let ((k0 (make-array n :element-type '(unsigned-byte 32)))
        (k1 (make-array n :element-type '(unsigned-byte 32)))
        (k2 (make-array n :element-type '(unsigned-byte 32)))
        (k3 (make-array n :element-type '(unsigned-byte 32)))
        (a0 (make-array n :element-type '(unsigned-byte 32)))
        (a1 (make-array n :element-type '(unsigned-byte 32)))
        (a2 (make-array n :element-type '(unsigned-byte 32)))
        (a3 (make-array n :element-type '(unsigned-byte 32)))
        (aux (make-array n :element-type 'fixnum))
        (cnt (make-array 65536 :element-type 'fixnum)))
    (declare (type (simple-array (unsigned-byte 32) (*)) k0 k1 k2 k3 a0 a1 a2 a3)
             (type (simple-array fixnum (*)) aux cnt)
             (type (simple-array fixnum (65536)) cnt))
    (dotimes (i n)
      (declare (type fixnum i))
      (let ((c (aref src (+ base (the fixnum (* (aref idx i) stride))))))
        (multiple-value-bind (w0 w1 w2 w3) (%cx-key4-df c)
          (setf (aref k0 i) (logand w0 #xffffffff)
                (aref k1 i) (logand w1 #xffffffff)
                (aref k2 i) (logand w2 #xffffffff)
                (aref k3 i) (logand w3 #xffffffff)))))
    (let ((s0 k0) (s1 k1) (s2 k2) (s3 k3)
          (d0 a0) (d1 a1) (d2 a2) (d3 a3)
          (si idx) (di aux))
      (declare (type (simple-array (unsigned-byte 32) (*)) s0 s1 s2 s3 d0 d1 d2 d3)
               (type (simple-array fixnum (*)) si di))
      (dotimes (pass 8)
        (let* ((wi (ash pass -1))
               (shift (the fixnum (if (evenp pass) 0 16)))
               ;; LSD：先最低显著字 IL(w3) → IH(w2) → RL(w1) → RH(w0)
               (kk (case wi (0 s3) (1 s2) (2 s1) (t s0))))
          (declare (type fixnum wi shift)
                   (type (simple-array (unsigned-byte 32) (*)) kk))
          (fill cnt 0)
          (dotimes (i n)
            (declare (type fixnum i))
            (let ((d (the fixnum (logand (ash (aref kk i) (the fixnum (- shift)))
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
            (let* ((d (the fixnum (logand (ash (aref kk i) (the fixnum (- shift)))
                                          #xffff)))
                   (p (aref cnt d)))
              (declare (type fixnum d p))
              (setf (aref d0 p) (aref s0 i)
                    (aref d1 p) (aref s1 i)
                    (aref d2 p) (aref s2 i)
                    (aref d3 p) (aref s3 i)
                    (aref di p) (aref si i))
              (setf (aref cnt d) (the fixnum (1+ p))))))
        (rotatef s0 d0) (rotatef s1 d1) (rotatef s2 d2) (rotatef s3 d3)
        (rotatef si di)))
    idx))

(defun %cx-radix-argsort-64 (src base stride idx n)
  "complex64 版本：2 字键 × 4 遍 16-bit。"
  (declare (type (simple-array (complex single-float) (*)) src)
           (type (simple-array fixnum (*)) idx)
           (type fixnum base stride n)
           (optimize (speed 3) (safety 1)))
  (let ((k0 (make-array n :element-type '(unsigned-byte 32)))
        (k1 (make-array n :element-type '(unsigned-byte 32)))
        (a0 (make-array n :element-type '(unsigned-byte 32)))
        (a1 (make-array n :element-type '(unsigned-byte 32)))
        (aux (make-array n :element-type 'fixnum))
        (cnt (make-array 65536 :element-type 'fixnum)))
    (declare (type (simple-array (unsigned-byte 32) (*)) k0 k1 a0 a1)
             (type (simple-array fixnum (*)) aux)
             (type (simple-array fixnum (65536)) cnt))
    (dotimes (i n)
      (declare (type fixnum i))
      (let ((c (aref src (+ base (the fixnum (* (aref idx i) stride))))))
        (multiple-value-bind (w0 w1) (%cx-key2-sf c)
          (setf (aref k0 i) (logand w0 #xffffffff)
                (aref k1 i) (logand w1 #xffffffff)))))
    (let ((s0 k0) (s1 k1) (d0 a0) (d1 a1) (si idx) (di aux))
      (declare (type (simple-array (unsigned-byte 32) (*)) s0 s1 d0 d1)
               (type (simple-array fixnum (*)) si di))
      (dotimes (pass 4)
        (let* ((wi (ash pass -1))
               (shift (the fixnum (if (evenp pass) 0 16)))
               ;; LSD：先最低显著字 IK(w1) → RK(w0)
               (kk (if (= wi 0) s1 s0)))
          (declare (type fixnum wi shift)
                   (type (simple-array (unsigned-byte 32) (*)) kk))
          (fill cnt 0)
          (dotimes (i n)
            (declare (type fixnum i))
            (let ((d (the fixnum (logand (ash (aref kk i) (the fixnum (- shift)))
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
            (let* ((d (the fixnum (logand (ash (aref kk i) (the fixnum (- shift)))
                                          #xffff)))
                   (p (aref cnt d)))
              (declare (type fixnum d p))
              (setf (aref d0 p) (aref s0 i)
                    (aref d1 p) (aref s1 i)
                    (aref di p) (aref si i))
              (setf (aref cnt d) (the fixnum (1+ p))))))
        (rotatef s0 d0) (rotatef s1 d1) (rotatef si di)))
    idx))

(defun %cx-radix-sort-128 (v base n)
  "按字典序原地排序 V[BASE, BASE+N)（complex128，稳定）。"
  (declare (type (simple-array (complex double-float) (*)) v)
           (type fixnum base n)
           (optimize (speed 3) (safety 1)))
  (let ((idx (make-array n :element-type 'fixnum))
        (aux (make-array n :element-type '(complex double-float))))
    (declare (type (simple-array fixnum (*)) idx)
             (type (simple-array (complex double-float) (*)) aux))
    (dotimes (i n) (declare (type fixnum i)) (setf (aref idx i) i))
    (%cx-radix-argsort-128 v base 1 idx n)
    (dotimes (i n)
      (declare (type fixnum i))
      (setf (aref aux i) (aref v (+ base (aref idx i)))))
    (replace v aux :start1 base :end1 (+ base n) :start2 0 :end2 n)
    v))

(defun %cx-radix-sort-64 (v base n)
  "按字典序原地排序 V[BASE, BASE+N)（complex64，稳定）。"
  (declare (type (simple-array (complex single-float) (*)) v)
           (type fixnum base n)
           (optimize (speed 3) (safety 1)))
  (let ((idx (make-array n :element-type 'fixnum))
        (aux (make-array n :element-type '(complex single-float))))
    (declare (type (simple-array fixnum (*)) idx)
             (type (simple-array (complex single-float) (*)) aux))
    (dotimes (i n) (declare (type fixnum i)) (setf (aref idx i) i))
    (%cx-radix-argsort-64 v base 1 idx n)
    (dotimes (i n)
      (declare (type fixnum i))
      (setf (aref aux i) (aref v (+ base (aref idx i)))))
    (replace v aux :start1 base :end1 (+ base n) :start2 0 :end2 n)
    v))

(defun %cx-sort-fiber (data base n)
  "按元素类型分派到原地排序内核（非复数缓冲区不会到这里）。
   长度 ≥ +CX-RADIX-MIN+ 走基数内核（先排下标再按置换 gather），
   更短的 fiber 仍走归并内核。"
  (let ((et (array-element-type data)))
    (cond ((equal et '(complex double-float))
           (if (>= n +cx-radix-min+)
               (%cx-radix-sort-128 data base n)
               (let ((aux (make-array (max n 1) :element-type '(complex double-float))))
                 (%cx-sort-fiber-f64 data base n aux))))
          ((equal et '(complex single-float))
           (if (>= n +cx-radix-min+)
               (%cx-radix-sort-64 data base n)
               (let ((aux (make-array (max n 1) :element-type '(complex single-float))))
                 (%cx-sort-fiber-f32 data base n aux))))
          (t (error "%cx-sort-fiber: 非复数缓冲区 ~a" et)))))

(defun %cx-sort-fiber-strided (data base stride n)
  "对 DATA 中「起点 BASE、步长 STRIDE、长度 N」的一条 fiber 原地排序。

   连续副本 + 归并内核复用：先把 strided fiber 收进临时连续数组，
   排完再写回（临时数组按元素类型分配，与 %CX-SORT-FIBER 同源）。"
  (let ((et (array-element-type data)))
    (cond
      ((equal et '(complex double-float))
       (let ((tmp (make-array (max n 1) :element-type '(complex double-float))))
         (dotimes (i n) (setf (aref tmp i) (aref data (+ base (* i stride)))))
         (%cx-sort-fiber tmp 0 n)
         (dotimes (i n) (setf (aref data (+ base (* i stride))) (aref tmp i)))))
      ((equal et '(complex single-float))
       (let ((tmp (make-array (max n 1) :element-type '(complex single-float))))
         (dotimes (i n) (setf (aref tmp i) (aref data (+ base (* i stride)))))
         (%cx-sort-fiber tmp 0 n)
         (dotimes (i n) (setf (aref data (+ base (* i stride))) (aref tmp i)))))
      (t (error "%cx-sort-fiber-strided: 非复数缓冲区 ~a" et)))))

;;; ------------------------------------------------------------------
;;; 10.5 顺序统计：quickselect（median / nanmedian 共用）
;;;
;;; 为什么需要它：取一个中位数只要 O(N)，而排序是 O(N log N)。此前的实现是
;;; `(vt-sort flat)` 再按 `(floor n 2)` 取下标 —— 1M complex128 实测 **225 ms**，
;;; 而同形 float64 走已有的 %SELECT-DOUBLE 只要 **28 ms**（8 倍差价全部来自
;;; 「为了取一个元素排了整份数据」）。numpy 的复数 median 同样走 introselect。
;;;
;;; 三条设计与 %SELECT-DOUBLE 对齐，每条都对应一类**实测过**的真实输入：
;;;
;;;  1. **三分区**（<, =, >），不是 Lomuto 两分区。两分区在「大量重复值」上
;;;     退化成一趟只剥掉 pivot 那一个元素。复数尤其危险：网格数据
;;;     （实部、虚部都取自少数几个值）重复率极高。
;;;  2. **三数取中 + 访问量上限 4N**。三分区在坏排列上仍会退化，累计访问
;;;     超过 4N 就直接整段排序再取第 K 个，把最坏情况钉在 O(N log N)。
;;;  3. **比较器不做 NaN 判定**。调用方在「收数那一趟」已经统计过 NaN 个数
;;;     （%CX-FILL-FIBER 的返回值），有 NaN 就走 NaN 语义、根本到不了这里。
;;;     若改用 %C-LEX-COMPARE，每次比较要判 4 个分量的 NaN，实测贵 1.9 倍。
;;; ------------------------------------------------------------------

(defmacro %def-cx-select-kernel (cmp-name sel-name ctype rtype)
  "生成 CMP-NAME（字典序 -1/0/1，不判 NaN）与 SEL-NAME（就地 quickselect）。"
  `(progn
     (declaim (inline ,cmp-name))
     (defun ,cmp-name (a b)
       "字典序比较，返回 -1 / 0 / 1。**不做 NaN 判定**：调用方保证缓冲区无 NaN
       （见 %CX-SELECT-IN 的前置条件）。"
       (declare (type ,ctype a b) (optimize (speed 3) (safety 1)))
       (let ((ar (%creal a)) (ai (%cimag a))
             (br (%creal b)) (bi (%cimag b)))
         (declare (type ,rtype ar ai br bi))
         (cond ((< ar br) -1)
               ((> ar br) 1)
               ((< ai bi) -1)
               ((> ai bi) 1)
               (t 0))))

     (defun ,sel-name (v n k)
       "返回 V[0,N) 中第 K 小（0 基）的值；V 被就地重排（元素集合不变）。
       前置条件：V 中**无 NaN**（见文件头注释第 3 条）。"
       (declare (type (simple-array ,ctype (*)) v)
                (type fixnum n k)
                (optimize (speed 3) (safety 1)))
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
             ;; 三数取中：把中位数换到 LO 位当 pivot
             (let ((mid (the fixnum (floor (+ lo hi) 2))))
               (declare (type fixnum mid))
               (when (plusp (,cmp-name (aref v mid) (aref v hi))) (swp mid hi))
               (when (plusp (,cmp-name (aref v lo) (aref v hi))) (swp lo hi))
               (when (plusp (,cmp-name (aref v mid) (aref v lo))) (swp mid lo)))
             (let ((pivot (aref v lo))
                   (lt lo)              ; [lo, lt)  < pivot
                   (gt hi)              ; (gt, hi]  > pivot
                   (i lo))
               (declare (type fixnum lt gt i) (type ,ctype pivot))
               (loop
                 (when (> i gt) (return))
                 (incf visits)
                 (let ((c (,cmp-name (aref v i) pivot)))
                   (cond ((minusp c) (swp lt i) (incf lt) (incf i))
                         ((plusp c) (swp i gt) (decf gt))
                         (t (incf i)))))
               ;; 退化护栏：整段排序后直接取第 K 个（缓冲区仍含全部 N 个元素）
               (when (> visits limit)
                 (%cx-sort-fiber v 0 n)
                 (return (aref v k)))
               (cond ((< k lt) (setf hi (the fixnum (1- lt))))
                     ((> k gt) (setf lo (the fixnum (1+ gt))))
                     (t (return pivot))))))))))

(%def-cx-select-kernel %cx-select-cmp-d %cx-select-f64
    (complex double-float) double-float)
(%def-cx-select-kernel %cx-select-cmp-s %cx-select-f32
    (complex single-float) single-float)

(defun %cx-select-in (buf n k)
  "按 BUF 的元素类型分派到 quickselect，返回第 K 小（0 基）。
   前置条件：BUF[0,N) 中无 NaN；N ≥ 1；0 ≤ K < N。"
  (let ((et (array-element-type buf)))
    (cond ((equal et '(complex double-float)) (%cx-select-f64 buf n k))
          ((equal et '(complex single-float)) (%cx-select-f32 buf n k))
          (t (error "%cx-select-in: 非复数缓冲区 ~a" et)))))

(defun %cx-fill-fiber (dst src base stride n)
  "把 SRC 中「起点 BASE、步长 STRIDE、长度 N」的 fiber 收到 DST[0,N)。
   返回 **NaN 个数** —— 收数这一趟顺便数掉，省掉一次独立的 ISNAN 全扫描
   （median 的调用点本来就要先判「整份数据有没有 NaN」）。"
  (macrolet ((pull (ctype)
               `(let ((d (the (simple-array ,ctype (*)) src))
                      (o (the (simple-array ,ctype (*)) dst)))
                  (declare (type fixnum base stride n)
                           (optimize (speed 3) (safety 1)))
                  (let ((nans 0))
                    (declare (type fixnum nans))
                    (if (= stride 1)
                        (dotimes (i n)
                          (let ((z (aref d (the fixnum (+ base i)))))
                            (setf (aref o i) z)
                            (when (%cx-nan-p z) (incf nans))))
                        (dotimes (i n)
                          (let ((z (aref d (the fixnum (+ base (* i stride))))))
                            (setf (aref o i) z)
                            (when (%cx-nan-p z) (incf nans)))))
                    nans))))
    (let ((et (array-element-type src)))
      (with-float-safe
        (cond ((equal et '(complex double-float)) (pull (complex double-float)))
              ((equal et '(complex single-float)) (pull (complex single-float)))
              (t (error "%cx-fill-fiber: 非复数缓冲区 ~a" et)))))))

(defun %cx-compact-fiber (dst src base stride n)
  "把 SRC 中「起点 BASE、步长 STRIDE、长度 N」的 fiber 的**非 NaN** 元素
   紧收到 DST[0,M)，返回 M。

   与 %CX-FILL-FIBER 的区别：这里丢弃 NaN（nanmedian 语义），那边计数后
   原样保留。两者都做**类型特化**的写入 —— 用 `(array-element-type ...)`
   在运行期决定的通用 AREF 会让 SBCL 走泛型路径（1M complex128 实测
   多付约 28 ms，见 §16.14.6）。"
  (macrolet ((pull (ctype)
               `(let ((d (the (simple-array ,ctype (*)) src))
                      (o (the (simple-array ,ctype (*)) dst)))
                  (declare (type fixnum base stride n)
                           (optimize (speed 3) (safety 1)))
                  (let ((m 0))
                    (declare (type fixnum m))
                    (if (= stride 1)
                        (dotimes (i n)
                          (let ((z (aref d (the fixnum (+ base i)))))
                            (unless (%cx-nan-p z)
                              (setf (aref o m) z)
                              (incf m))))
                        (dotimes (i n)
                          (let ((z (aref d (the fixnum (+ base (* i stride))))))
                            (unless (%cx-nan-p z)
                              (setf (aref o m) z)
                              (incf m)))))
                    m))))
    (let ((et (array-element-type src)))
      (with-float-safe
        (cond ((equal et '(complex double-float)) (pull (complex double-float)))
              ((equal et '(complex single-float)) (pull (complex single-float)))
              (t (error "%cx-compact-fiber: 非复数缓冲区 ~a" et)))))))

(defun %cx-sort-axis-inner (tensor axis &key index)
  "排序实现体（陷阱已由 %CX-SORT-AXIS 屏蔽）。

   选路（两条都是「先落成连续副本，再按 fiber 处理」）：
     · sort（无 INDEX）：fiber 直接用归并内核原地排（零 cons / 零 funcall）；
     · argsort（INDEX=T）：fiber 用 %CX-ARGSORT-FIBER 对 fixnum 下标向量做
       稳定排序，比较器内联进归并循环（不再是每比较一次 funcall）。"
  (let* ((in (ensure-vt tensor))
         (flat (%cx-flat in))
         (shape (vt-shape flat))
         (rank (length shape))
         (ax (if axis (vt-normalize-axis axis rank) nil)))
    (if (null ax)
        ;; ---------- 展平 ----------
        (let* ((n (vt-size flat))
               (src (vt-data flat)))
          (if index
              (let* ((res (make-vt (list n) 0 :dtype :int64))
                     (rd (vt-data res))
                     (idx (make-array n :element-type 'fixnum))
                     (aux (make-array n :element-type 'fixnum)))
                (declare (type (simple-array fixnum (*)) idx aux))
                (dotimes (i n) (setf (aref idx i) i))
                (%cx-argsort-fiber src 0 1 idx aux n)
                (dotimes (i n) (setf (aref rd i) (aref idx i)))
                res)
              (let* ((res (%cx-flat (vt-copy flat)))
                     (rd (vt-data res)))
                (%cx-sort-fiber rd 0 n)
                (setf (vt-shape res) (list n)
                      (vt-strides res) (list 1)
                      (vt-offset res) 0)
                res)))
        ;; ---------- 单轴 ----------
        (multiple-value-bind (head dim ax-stride) (%cx-fiber-geom shape ax)
          (declare (type fixnum head dim ax-stride))
          (if index
              (let* ((res (make-vt shape 0 :dtype :int64))
                     (rd (vt-data res))          ; res 是新建连续张量，offset=0
                     (src (vt-data flat))
                     (idx (make-array (max dim 1) :element-type 'fixnum))
                     (aux (make-array (max dim 1) :element-type 'fixnum)))
                (declare (type (simple-array fixnum (*)) idx aux))
                (dotimes (h head)
                  (declare (type fixnum h))
                  (let ((row (the fixnum (* h dim ax-stride))))
                    (declare (type fixnum row))
                    (dotimes (t2 ax-stride)
                      (declare (type fixnum t2))
                      (dotimes (j dim) (setf (aref idx j) j))
                      (%cx-argsort-fiber src (the fixnum (+ row t2)) ax-stride
                                         idx aux dim)
                      (dotimes (j dim)
                        (setf (aref rd (+ row t2 (the fixnum (* j ax-stride))))
                              (aref idx j))))))
                res)
              (let* ((res (%cx-flat (vt-copy flat)))
                     (rd (vt-data res)))
                (dotimes (h head)
                  (declare (type fixnum h))
                  (let ((row (the fixnum (* h dim ax-stride))))
                    (declare (type fixnum row))
                    (dotimes (t2 ax-stride)
                      (declare (type fixnum t2))
                      (%cx-sort-fiber-strided rd (+ row t2) ax-stride dim))))
                res))))))

(defun %cx-op-sort (tensor &key (axis -1))
  "升序排序（对标 numpy.sort）。AXIS 缺省 -1；AXIS=NIL 展平。

   复数（§16.8）：numpy 2.x 对复数采用**字典序**（先实部、再虚部），
   NaN 排末尾；本函数与之一致。"
(%cx-sort-axis (ensure-vt tensor) axis))


(defun %cx-op-argsort (tensor &key (axis -1))
  "返回升序排序后的下标（对标 numpy.argsort）。复数按字典序（同 vt-sort）。"
(%cx-sort-axis (ensure-vt tensor) axis :index t))


(declaim (inline %cx-elem-nan-p))
(defun %cx-elem-nan-p (z)
  "复数元素是否含 NaN（任一分量为 NaN 即为真）。与 numpy 一致：复数里
   只要有一个分量是 NaN，整个元素按「NaN」对待（median 要传播、nanmedian 要跳过）。"
  (or (%cx-nan-p (%creal z)) (%cx-nan-p (%cimag z))))

;; 注：旧有的 `%CX-HAS-NAN-P`（单趟扫描判是否有 NaN）已删除 —— median 的
;; 两条路径都需要「先收进缓冲」再 quickselect，而收数本来就要逐元素看一遍，
;; 于是 NaN 计数并进了 %CX-FILL-FIBER / %CX-COMPACT-FIBER 的返回值，省掉一整趟。

(defun %cx-op-median (tensor &key axis keepdims)
  "中位数（对标 numpy.median）。复数按字典序排序后取中位；
   偶数长度取两中位的复数均值（与 numpy 一致）。

   AXIS=NIL 时与实数路径 / numpy 一致：**先展平再取全局中位**（0 维标量），
   KEEPDIMS 时形状为全 1（3×4 → (1 1)）。
   轴长（或总元素数）为 0 → NaN+NaN i（numpy 同）。

   v1.3 修复两处与实数路径的分叉（都是静默错值，不报错）：
   1. AXIS=NIL 时原实现取 `(1- rank)`，即偷偷按**末轴**归约 ——
      (3 4) 输入返回 3 个中位、形状 (3)，而实数路径与 numpy 都返回 1 个标量；
   2. 空 fiber 时 `lo=(floor -1 2)=-1`，配合 (safety 1) 静默读出 0，
      返回 0+0i 而非 NaN（实数路径这边是显式的 nanv）。"
(with-float-safe
  (let* ((in (ensure-vt tensor))
         (rank (length (vt-shape in)))
         (dt (vt-dtype in)))
   (labels ((nan-elem ()
              ;; 与输入同精度的 NaN+NaNj
              (let ((nv (coerce +vt-dfloat-nan+
                                (vt-dtype->lisp-type
                                 (vt-complex-real-dtype dt)))))
                (complex nv nv))))
     ;; 第 26 轮：两条路径都从「全排序」改成 **quickselect**。取中位数只需
     ;; O(N)，排序是 O(N log N) —— 1M complex128 实测 225 ms → 38 ms。
     ;; 注意三件事：
     ;;   · 缓冲区必须**独立分配**：VT-RAVEL / VT-CONTIGUOUS 对连续输入是
     ;;     零拷贝视图，就地重排会改到调用方的数据；
     ;;   · NaN 判定与收数合成一趟（%CX-FILL-FIBER 的返回值），不再单独
     ;;     调 %CX-HAS-NAN-P 扫一遍；
     ;;   · 偶数长度要取两个顺序统计量，`%CX-SELECT-IN` 只重排不改元素集合，
     ;;     所以同一缓冲区连调两次是安全的（第 K 小的**值**与排列无关）。
     (if (null axis)
         ;; ---------------- 全局归约（axis=nil ≡ 先 ravel）----------------
         (let* ((flat (%cx-flat in))
                (rv (vt-ravel flat))
                (n (the fixnum (vt-size rv)))
                (out-shape (when keepdims (make-list rank :initial-element 1)))
                (res (make-vt out-shape 0 :dtype dt))
                (rd (vt-data res))
                (ro (the fixnum (vt-offset res))))
           (if (zerop n)
               (setf (aref rd ro) (nan-elem))
               (let* ((buf (make-array n :element-type (array-element-type (vt-data rv))))
                      (lo (the fixnum (floor (1- n) 2)))
                      (hi (the fixnum (floor n 2))))
                 (if (plusp (%cx-fill-fiber buf (vt-data rv) (vt-offset rv)
                                            (first (vt-strides rv)) n))
                     ;; numpy：整表含 NaN → 结果 NaN（不忽略）；实数路径同
                     (setf (aref rd ro) (nan-elem))
                     ;; 平均值在 double 下算完再 cast：c64 的 res 元素类型是
                     ;; (complex single-float)，直接 setf 会撞类型断言。
                     (setf (aref rd ro)
                           (if (= lo hi)
                               (%cx-select-in buf n lo)
                               (vt-cast (* 0.5d0 (+ (%cx-select-in buf n lo)
                                                    (%cx-select-in buf n hi)))
                                        dt))))))
           res)
         ;; ---------------- 轴归约 ----------------
         (let* ((ax (vt-normalize-axis axis rank))
                ;; 只读视图（不再需要 vt-sort：排序结果本身已无用）
                (flat (%cx-flat in))
                (shape (vt-shape flat))
                (n (nth ax shape))
                (out-shape (%cx-keepdims-shape (vt-shape in) (list ax) keepdims))
                (res (make-vt out-shape 0 :dtype dt))
                (data (vt-data flat))
                (off (the fixnum (vt-offset flat))))
           (if (zerop n)
               ;; 空 fiber：numpy 给 NaN+NaN i，不是 0
               (let ((rd (vt-data res))
                     (ro (the fixnum (vt-offset res)))
                     (nanv (nan-elem)))
                 (dotimes (k (vt-size res))
                   (setf (aref rd (+ ro k)) nanv))
                 res)
               (multiple-value-bind (starts ax-stride dim-ax)
                   (%cx-fiber-starts shape ax)
                 (declare (ignore dim-ax))
                 (let ((vals (make-array (length starts)))
                       (buf (make-array n :element-type (array-element-type data)))
                       (lo (the fixnum (floor (1- n) 2)))
                       (hi (the fixnum (floor n 2)))
                       (nanv (nan-elem)))
                   (declare (type fixnum lo hi))
                   (loop for s across starts
                         for i from 0
                         do (setf (aref vals i)
                                  ;; %CX-FIBER-STARTS 给的是 offset=0 布局下的
                                  ;; 线性偏移，这里要补回视图自身的 OFFSET
                                  (if (plusp (%cx-fill-fiber buf data (+ off s)
                                                             ax-stride n))
                                      nanv  ; numpy：该 fiber 含 NaN → 该处 NaN
                                      (if (= lo hi)
                                          (%cx-select-in buf n lo)
                                          (* 0.5d0
                                             (+ (%cx-select-in buf n lo)
                                                (%cx-select-in buf n hi)))))))
                   (%cx-write-flat res vals dt))))))))))


;;; ==================================================================
;;; 11.5 矩阵乘法 / 点积 / 外积（专用内核）
;;;
;;; 为什么不走 vt-einsum：einsum 的 supported-types 只有 4 种实数类型，
;;; 其结果缓冲区按这 4 种分配 —— 复数输入会得到 double-float 缓冲并
;;; 在写回时报 "is not of type DOUBLE-FLOAT"。为 matmul 家族
;;; 写一个独立的通用内核（先 contiguous 落地，再三重/二重循环），
;;; 语义与 einsum 的 `...ij,...jk->...ik` 完全一致（§16.13）。
;;; ==================================================================

(defun %cx-matmul-2d (a b)
  "复数 (m,k)@(k,n) → (m,n)，A/B 均为 C 连续。

   类型特化三重循环（i-k-j 次序，内层连续访存）。实测 256x256：
   泛型版 1748ms → 特化版见 test/complex-bench.lisp。

   ⚠ A/B 的 **offset 必须透传**（§16.22）：
   VT-CONTIGUOUS 对「本身已连续」的切片视图是零拷贝，offset 保留原值
   （如 (vt-slice (vt-ravel a) i j) 得到的 1D 片段）。原实现按扁平下标
   从 0 起算，批量 matmul 的每个 batch 切片都会读到基数组开头 → 结果
   静默错误（einsum 与 matmul 差 ~3.3）。同一根因见 manip.lisp 的
   「扁平化 + 强制 offset=0」一节。"
  (let* ((m (first (vt-shape a)))
         (k (second (vt-shape a)))
         (n (second (vt-shape b))))
    ;; 收缩轴校验：本内核按 (m k) (k n) 直接取下标，从不比较 A 的末维与 B 的
    ;; 倒数第二维 —— 不校验时 (4 4)@(2 2) 会按 k=4 越界读 B 并返回 (4 2) 的
    ;; 垃圾（VT-MATMUL 的入口校验兜住常规调用，这里兜住 %CX-MATMUL 的其它
    ;; 调用方，如 %CX-OP-DOT）。
    (%matmul-check-core a b)
    (let ((res (make-vt (list m n) 0 :dtype (vt-dtype a))))
      (when (plusp (* m k n))
        (%cx-matmul-run (vt-data a) (vt-data b) (vt-data res)
                        (the fixnum (vt-offset a))
                        (the fixnum (vt-offset b))
                        (the fixnum (vt-offset res))
                        m k n))
      res)))

;;; ------------------------------------------------------------------
;;; 11.5.1 复数 GEMM 的「行内核」（对照 linalg.lisp 的 %MATMUL-DF-ROWS）
;;;
;;; 旧内核是 i-p-j 三重循环，但每个元素都由 (i,j,p) **重算**
;;; 扁平下标，并且整段落在 %CX-DISPATCH 的 (safety 1) 里。实测（n=256，
;;; 单线程，只计内核本身、不含 make-vt/contiguous，见 §16.27 消融表）：
;;;
;;;     旧内核（safety 1 + 下标重算 + 无展开）        24.2 ms
;;;     + safety 0（索引可证不越界，§16.14.1 第 2 类）  22.0 ms
;;;     + 指针递推（行起点只算一次，内层只 incf）        14.1 ms
;;;     + j 维 4 路展开                                13.5 ms
;;;
;;; 三项收益互不重叠，且**全部来自代码形态**，与「复数」无关 —— 实数
;;; 内核 %MATMUL-DF-ROWS 一开始就是这三件事（safety 0 / 指针递推 /
;;; 4 路展开），差距的根因就在这里，而不是复数算术本身。
;;;
;;; 为什么**不**做 SoA（拆成 re/im 两个 double 数组）或 B 打包：
;;; 实测更慢（SoA+打包 22.9ms、SoA 单累加器 75.2ms，均劣于 13.5ms）。
;;; SBCL 的复数 * / + 是开码的：specialized 数组里的 (complex double-float)
;;; 按 16 字节就地读写，不装箱、不 GC 分配；反倒是拆出来的索引运算更贵。
;;; 因此这里保留「boxed complex 缓冲区 + * 算子」，只对齐循环形态。
;;;
;;; 索引安全性：a-row/c-row 由 i 维推出，b-ptr 由 p 维推出，c-ptr/b-ptr
;;; 与 j 维同步 +1 —— 上界分别是 a-off+m*k / c-off+m*n / b-off+k*n，
;;; 与缓冲区长度完全一致，故可用 (safety 0)（与 %MATMUL-DF-ROWS 同级）。
;;; ⚠ 本函数**不清零也不重置** C：调用方负责，语义是「C += A@B」。
;;;   这样 vt-matmul（先清零）与 einsum 的增量累加（§16.21）能共用一份内核。
;;; ------------------------------------------------------------------

(defmacro %def-cx-matmul-rows (name ctype)
  "生成一个复数 GEMM 行内核 NAME（元素类型 CTYPE，如 (complex double-float)）。
   签名与 %MATMUL-*-ROWS 一致：(A B C K N A-OFF B-OFF C-OFF I-START I-END)。"
  `(progn
     (declaim (inline ,name))
     (defun ,name (a b c k n a-off b-off c-off i-start i-end)
       (declare (type (simple-array ,ctype (*)) a b c)
                (type fixnum k n a-off b-off c-off i-start i-end)
                (optimize (speed 3) (safety 0) (debug 0) (compilation-speed 0)))
       (let ((n4 (the fixnum (* (floor n 4) 4))))
         (declare (type fixnum n4))
         (loop for i of-type fixnum from i-start below i-end do
           (let ((a-row (the fixnum (+ a-off (the fixnum (* i k)))))
                 (c-row (the fixnum (+ c-off (the fixnum (* i n))))))
             (declare (type fixnum a-row c-row))
             (loop for p of-type fixnum from 0 below k do
               (let ((av (aref a (the fixnum (+ a-row p))))
                     (b-ptr (the fixnum (+ b-off (the fixnum (* p n)))))
                     (c-ptr c-row))
                 (declare (type ,ctype av) (type fixnum b-ptr c-ptr))
                 ;; 主循环：j 维 4 路展开，c-ptr/b-ptr 与 j 同步 +1（不重算下标）
                 (loop for j of-type fixnum from 0 below n4 by 4 do
                   (incf (aref c c-ptr)
                         (the ,ctype (* av (aref b b-ptr))))
                   (incf (aref c (the fixnum (1+ c-ptr)))
                         (the ,ctype (* av (aref b (the fixnum (1+ b-ptr))))))
                   (incf (aref c (the fixnum (+ c-ptr 2)))
                         (the ,ctype (* av (aref b (the fixnum (+ b-ptr 2))))))
                   (incf (aref c (the fixnum (+ c-ptr 3)))
                         (the ,ctype (* av (aref b (the fixnum (+ b-ptr 3))))))
                   (incf c-ptr 4)
                   (incf b-ptr 4))
                 ;; 尾部（n 不是 4 的倍数）
                 (loop for j of-type fixnum from n4 below n do
                   (incf (aref c c-ptr)
                         (the ,ctype (* av (aref b b-ptr))))
                   (incf c-ptr)
                   (incf b-ptr))))))))))

(%def-cx-matmul-rows %cx-matmul-cdd-rows (complex double-float))
(%def-cx-matmul-rows %cx-matmul-css-rows (complex single-float))

(defun %cx-matmul-run (ad bd rd a-off b-off c-off m k n)
  "C[m,n] = A[m,k] @ B[k,n]（C 连续、复数同精度；三者的 offset 由调用方给出）。

   三步：① 按元素类型选定行内核；② 清零 C；③ 按 *ENABLE-PARALLEL-MATMUL*
   与 *MATMUL-PARALLEL-THRESHOLD* 决定单线程还是按行切块多线程 ——
   这段调度**直接复用实数线的 CALL-PARALLEL-GEMM**（linalg.lisp），
   因此复数与实数的并行语义（阈值、线程数、行切法）完全一致。

   清零与累加**刻意分成两趟**：实测「把 p=0 折进内核直接写 C」反而更慢
   （n=256: 14.6ms vs 13.5ms），因为写了 4 份 j 展开的初始化代码、
   挤掉了内层循环的寄存器分配。"
  (%cx-dispatch ad a zero
    (%cx-dispatch bd b zero2
      (%cx-dispatch rd c zero3
        ;; ① 清零（整块一趟，连续访存）
        (dotimes (i m)
          (declare (type fixnum i))
          (let ((c-row (the fixnum (+ c-off (the fixnum (* i n))))))
            (declare (type fixnum c-row))
            (dotimes (j n)
              (declare (type fixnum j))
              (setf (aref c (the fixnum (+ c-row j))) zero))))
        ;; ②③ 选内核 + 调度
        (if (equal (array-element-type ad) '(complex double-float))
            (call-parallel-gemm #'%cx-matmul-cdd-rows
                                a b c m k n a-off b-off c-off)
            (call-parallel-gemm #'%cx-matmul-css-rows
                                a b c m k n a-off b-off c-off))))))

(defun %cx-dot-1d (a b)
  "复数向量点积 → 0 维张量（不取共轭，对标 numpy.dot）。"
  (let* ((n (vt-size a))
         (ad (vt-data a)) (bd (vt-data b))
         ;; ⚠ 必须带 offset：VT-CONTIGUOUS 对已连续视图是零拷贝，
         ;; 其 offset 未必为 0（如 a[3:] 的切片）。
         (ao (the fixnum (vt-offset a)))
         (bo (the fixnum (vt-offset b)))
         (acc (vt-dtype-default-value (vt-dtype a))))
    (dotimes (i n)
      (setf acc (+ acc (* (aref ad (the fixnum (+ ao i)))
                          (aref bd (the fixnum (+ bo i)))))))
    (make-vt nil acc :dtype (vt-dtype a))))

;;; 11.6 einsum 复数 GEMM / 内积快路径（§16.21）
;;;
;;; 复数 einsum 的正确性由通用累加状态机保证，但那条路径每个元素都要
;;; 走「补码递推 + 逐张量 aref」，256×256 的 `ij,jk->ik` 实测 2526ms，
;;; 而 vt-matmul 只要 44ms（≈57×）。这里给 einsum 提供两个内核：
;;;
;;;   %CX-GEMM-STRIDED —— 带 strides 的 A@B 增量累加（einsum 的 BMM 通道）
;;;   %CX-EINSUM-DOT   —— 全收缩内积 "i,i->"
;;;
;;; 两者都由 complex.lisp 在加载期注册到 linalg.lisp 的钩子上，
;;; 因此 linalg.lisp（先编译）不需要知道复数层存在（§16.12 分派约定）。
;;; ==================================================================

(defun %cx-gemm-strided (ad bd rd m k n a-off b-off c-off
                         sa-i sa-j sb-j sb-k sc-i sc-k)
  "C += A @ B（复数，增量累加；C 由调用方清零）。

   A: m×k，行步长 SA-I、列步长 SA-J；B: k×n，SB-J/SB-K；
   C: m×n，SC-I/SC-K。语义 = einsum 的 `...ij,...jk->...ik`（不取共轭）。

   SA-J、SB-K、SC-K 全为 1 时（A 行内连续 + C 连续，即 `ij,jk->ik`
   的常规情形）走 i-p-j 特化循环，内层连续访存 —— 与 vt-matmul 同款
   内核；否则（转置 / 广播 / 非连续 :out）走通用 strided 循环，
   仍是元素类型特化代码，比通用状态机快一个数量级。

   若布局**进一步**与「连续 NN」逐项相同（SA-I=k、SB-J=n、SC-I=n，
   即 A 行距 = k、B 行距 = n、C 行距 = n），则直接委托给
   %CX-MATMUL-*-ROWS —— 与 vt-matmul 用的是**同一份行内核**（4 路展开
   + 指针递推）。这样两边的累加次序（i→p→j 递增）逐位一致，
   einsum 与 vt-matmul 的结果仍然 bit-for-bit 相等（§16.21.5 的验收项）。"
  (%cx-dispatch ad a zero
    (%cx-dispatch bd b zero2
      (%cx-dispatch rd c zero3
        (cond
          ;; (a) 连续 NN：与 vt-matmul 共用行内核（最快）
          ((and (= sa-j 1) (= sb-k 1) (= sc-k 1)
                (= sa-i k) (= sb-j n) (= sc-i n))
           (if (equal (array-element-type ad) '(complex double-float))
               (%cx-matmul-cdd-rows a b c k n a-off b-off c-off 0 m)
               (%cx-matmul-css-rows a b c k n a-off b-off c-off 0 m)))
          ;; (b) A 行内连续 + C 连续，但行距不同（切片/子块/非连续 :out）
          ((and (= sa-j 1) (= sb-k 1) (= sc-k 1))
           (dotimes (ii m)
             (declare (type fixnum ii))
             (let ((a-row (the fixnum (+ a-off (the fixnum (* ii sa-i)))))
                   (c-row (the fixnum (+ c-off (the fixnum (* ii sc-i))))))
               (declare (type fixnum a-row c-row))
               (dotimes (pp k)
                 (declare (type fixnum pp))
                 (let ((av (aref a (the fixnum (+ a-row pp))))
                       (b-row (the fixnum (+ b-off (the fixnum (* pp sb-j))))))
                   (declare (type fixnum b-row))
                   (dotimes (jj n)
                     (declare (type fixnum jj))
                     (incf (aref c (the fixnum (+ c-row jj)))
                           (* av (aref b (the fixnum (+ b-row jj)))))))))))
          ;; (c) 通用 strided（转置 / 广播）
          (t
           (dotimes (ii m)
             (declare (type fixnum ii))
             (let ((a-row (the fixnum (+ a-off (the fixnum (* ii sa-i)))))
                   (c-row (the fixnum (+ c-off (the fixnum (* ii sc-i))))))
               (declare (type fixnum a-row c-row))
               (dotimes (pp k)
                 (declare (type fixnum pp))
                 (let ((av (aref a (the fixnum (+ a-row (the fixnum (* pp sa-j))))))
                       (b-row (the fixnum (+ b-off (the fixnum (* pp sb-j))))))
                   (declare (type fixnum b-row))
                   (dotimes (jj n)
                     (declare (type fixnum jj))
                     (incf (aref c (the fixnum (+ c-row (the fixnum (* jj sc-k)))))
                           (* av (aref b (the fixnum (+ b-row
                                                        (the fixnum (* jj sb-k))))))))))))))))))

(defun %cx-einsum-dot (a b)
  "einsum \"i,i->\" 的复数全收缩内积，返回复数**标量**（不取共轭）。
   A/B 由调用方保证已连续（这里仍按 offset 索引，见 %CX-DOT-1D 的注记）。"
  (let* ((n (vt-size a))
         (ad (vt-data a)) (bd (vt-data b))
         (ao (the fixnum (vt-offset a)))
         (bo (the fixnum (vt-offset b))))
    (%cx-dispatch ad aa zero
      (%cx-dispatch bd bb zero2
        (let ((acc zero)
              (pa ao)
              (pb bo))
          (declare (type fixnum pa pb))
          (dotimes (i n)
            (declare (type fixnum i))
            (setf acc (+ acc (* (aref aa pa) (aref bb pb))))
            (incf pa)
            (incf pb))
          acc)))))

(setf *cx-einsum-gemm-fn* #'%cx-gemm-strided
      *cx-einsum-dot-fn*  #'%cx-einsum-dot)

(defun %cx-batched-matmul (a b)
  "批量矩阵乘 (...,m,k)@(...,k,n) → (...,m,n)，支持 numpy 风格 batch 广播。

   逐 batch 调 %CX-MATMUL-RUN（带 offset 的 2D 内核），偏移量由 batch 轴的
   strides 递推得到 —— 因此下面两类此前的静默错误一并消失：
     · **offset 丢失**：原实现用 (vt-slice (vt-ravel a) ...) 切 batch，切片
       视图带着非零 offset，而 2D 内核从 0 起算 → 每个 batch 都读基数组开头，
       einsum 与 matmul 结果差 ~3.3（§16.22）。
     · **不支持广播**：(1,4,5)@(3,5,6) 原实现直接 reshape 失败；现在按
       维长 1 → stride 0 处理，与实数路径一致。"
  (let* ((sa (vt-shape a)) (sb (vt-shape b))
         (ra (length sa)) (rb (length sb))
         (ba (subseq sa 0 (- ra 2)))
         (bb (subseq sb 0 (- rb 2)))
         (bn (max (length ba) (length bb)))
         (npad-a (- bn (length ba)))
         (npad-b (- bn (length bb)))
         ;; numpy 语义：batch 维右对齐，缺的左侧补 1
         (ba* (append (make-list npad-a :initial-element 1) ba))
         (bb* (append (make-list npad-b :initial-element 1) bb))
         (batch (mapcar (lambda (x y)
                          (cond ((= x y) x)
                                ((= x 1) y)
                                ((= y 1) x)
                                (t (error "vt-matmul: 批量维不可广播：~a vs ~a"
                                          ba bb))))
                        ba* bb*))
         (m (nth (- ra 2) sa))
         (k (nth (1- ra) sa))
         (n (nth (1- rb) sb))
         (res (make-vt (append batch (list m n)) 0 :dtype (vt-dtype a)))
         (ad (vt-data a)) (bd (vt-data b)) (rd (vt-data res))
         (cs (vt-strides res)))
    (flet ((batch-strides (orig-dims orig-strs pad)
             "把 ORIG-DIMS/ORIG-STRS 右对齐到 BN 个 batch 轴（左侧补 0），
              并把「维长 1 但结果维 >1」的轴 stride 置 0（广播）。"
             (append (make-list pad :initial-element 0)
                     (loop for d in orig-dims
                           for s in orig-strs
                           for bd in (nthcdr pad batch)
                           collect (if (and (= d 1) (> bd 1)) 0 s)))))
      (let ((a-strs (batch-strides ba (subseq (vt-strides a) 0 (- ra 2)) npad-a))
            (b-strs (batch-strides bb (subseq (vt-strides b) 0 (- rb 2)) npad-b))
            (c-strs (subseq cs 0 bn))
            (a-off (the fixnum (vt-offset a)))
            (b-off (the fixnum (vt-offset b)))
            (c-off (the fixnum (vt-offset res))))
        (when (plusp (* m k n (reduce #'* batch :initial-value 1)))
          ;; 混合基数遍历 batch（零分配，递归深度 = batch 秩）
          (labels ((walk-batch (ax oa ob oc)
                     (cond
                       ((= ax bn)
                        (%cx-matmul-run ad bd rd oa ob oc m k n))
                       (t
                        (let ((dim (nth ax batch))
                              (stra (nth ax a-strs))
                              (strb (nth ax b-strs))
                              (strc (nth ax c-strs)))
                          (declare (type fixnum dim))
                          (dotimes (i dim)
                            (walk-batch (1+ ax)
                                (+ oa (* i stra))
                                (+ ob (* i strb))
                                (+ oc (* i strc)))))))))
            (walk-batch 0 a-off b-off c-off)))))
    res))

(defun %cx-matmul (a b)
  "复数 matmul 分派（语义同 numpy.matmul）。

   秩处理按 numpy 的「1-D 提升」规则统一做：A 为 1-D 时**前补**一个 1 变
   (1,k)，B 为 1-D 时**后补**一个 1 变 (k,1)；算完再把补出来的维度去掉。
   原实现只给 (1d,2d) 做了压维，(2d,1d) 却把 (m,1) 原样返回、
   (3d,1d) 直接走进批量内核崩掉：

     (vt-matmul 2x2 2)  → (2 1)    numpy / 实数路径都是 (2)
     (vt-matmul 3d   2)  → 报错     numpy 给 (3 2)

   两条路径（实数走 EINSUM 的 7 个秩分支、复数走本函数）本该同形，
   这一处正是它们分叉的地方。

   混型（实数 ⊔ 复数、complex64 ⊔ complex128）先提升到公共 dtype 再进内核：
   %CX-MATMUL-2D / %CX-BATCHED-MATMUL 都按 (VT-DTYPE A) 分配结果缓冲，
   不提升就会把复数写进 FLOAT64 数组（`%cx-dispatch: 非复数缓冲区`）——
   于是 (vt-matmul 实矩阵 复矩阵) 从**第一个元素**就崩，而 numpy 给
   complex128。两个入口都提升后，dt 恒为复数 dtype，缓冲类型自然对齐。"
  (let* ((a (ensure-vt a))
         (b (ensure-vt b))
         (dt (vt-promote-type (vt-dtype a) (vt-dtype b)))
         ;; 提升必须早于建缓冲，见 docstring 末段
         (a (if (eq (vt-dtype a) dt) a (vt-astype a dt)))
         (b (if (eq (vt-dtype b) dt) b (vt-astype b dt)))
         (sa (vt-shape a)) (sb (vt-shape b))
         (ra (length sa)) (rb (length sb))
         (pad-a (= ra 1))                  ; A 前补一维
         (pad-b (= rb 1))                  ; B 后补一维
         (a2 (if pad-a (vt-reshape a (list 1 (first sa))) a))
         (b2 (if pad-b (vt-reshape b (list (first sb) 1)) b))
         (ca (vt-contiguous a2)) (cb (vt-contiguous b2))
         ;; 收缩轴校验必须在选路**之前**：批量与 2D 内核都只从 A 取 k，
         ;; 然后按 k 去读 B —— 不校验就会越界读（见 %CX-MATMUL-2D）。
         ;; 用 A2/B2 校验（1-D 提升会改变秩，用原始形状会取错轴）。
         (raw (progn
                (%matmul-check-core a2 b2)
                (if (and (= (vt-order ca) 2) (= (vt-order cb) 2))
                    (%cx-matmul-2d ca cb)
                    (%cx-batched-matmul ca cb))))
         (rshape (vt-shape raw))
         (drop (remove nil (list (and pad-a (- (length rshape) 2))
                                 (and pad-b (1- (length rshape))))))
         (res (if drop
                  (vt-reshape raw (loop for i from 0 below (length rshape)
                                        unless (member i drop)
                                          collect (nth i rshape)))
                  raw)))
    (if (eq (vt-dtype res) dt) res (vt-astype res dt))))

(defun %cx-op-matmul (a b &key dtype out)
  "矩阵乘法 / 批量矩阵乘法（对标 numpy.matmul）。

   复数（§16.13）：走本层专用内核（不做共轭，与 numpy.matmul 一致：
   共轭点积要用 vt-vdot 语义，即 (vt-dot (vt-conj a) b)）。
   实数路径不变（einsum/SIMD 内核）。"
  (let ((r (%cx-matmul a b)))
    (when dtype (setf r (vt-astype r dtype)))
    (if out
        ;; :out 走 VT-CHECK-OUT 的严格契约（形状与 dtype 精确相等），
        ;; 与实数路径（vt-einsum）同口径。原实现直接 VT-COPY-INTO ——
        ;; 那是「能装就装」的宽松转换，于是把复数结果写进 float32 out
        ;; 会**静默取实部并降精度**，而实数路径对同样的 out 是报错的。
        (progn (vt-copy-into (vt-check-out out (vt-shape r) (vt-dtype r)
                                           :op-name "vt-matmul")
                             r)
               out)
        r)))


(defun %cx-op-dot (a b &key dtype out)
  "点积 / 内积（对标 numpy.dot）。复数：同 vt-matmul 语义，不取共轭。"
  (let ((r (%cx-matmul a b)))
    (when dtype (setf r (vt-astype r dtype)))
    (if out
        (progn (vt-copy-into (vt-check-out out (vt-shape r) (vt-dtype r)
                                           :op-name "vt-dot")
                             r)
               out)
        r)))


(defun %cx-op-outer (a b &key (flatten t) dtype out)
  "外积（对标 numpy.outer）。复数：全部按分量乘法，dtype 保持复数。

   实现就是 `a.reshape(-1,1) * b.reshape(1,-1)`（广播乘法），
   不调用任何实数内核 —— 因此与元素类型无关。"
(let* ((av (ensure-vt a))
       (bv (ensure-vt b))
       (af (if flatten (vt-ravel av) av))
       (bf (if flatten (vt-ravel bv) bv))
       (dt (or dtype (vt-promote-type (vt-dtype av) (vt-dtype bv))))
       (prod (vt-* (vt-reshape af (append (vt-shape af) (list 1)))
                   (vt-reshape bf (cons 1 (vt-shape bf)))))
       ;; 显式 :dtype 与自然提升不一致时才转换（避免多余拷贝）
       (r (if (eq (vt-dtype prod) dt) prod (vt-astype prod dt))))
  ;; ⚠ 原实现写成 (vt-reshape ... :dtype dt)：vt-reshape 只接受
  ;; (vt shape) 两个参数，多出的 :dtype 会变成第三个实参 →
  ;; "invalid number of arguments: 3"。复数外积**从来没跑通过**，
  ;; 而实数路径不走这里所以一直正常（§16.19）。
  (if out
      (progn (vt-copy-into (vt-check-out out (vt-shape r) dt
                                         :op-name "vt-outer")
                           r)
             out)
      r)))


(defun %cx-op-trace (matrix &key (offset 0) axis1 axis2 dtype out)
  "矩阵迹（对角线之和，对标 numpy.trace）。复数保持复数 dtype。

   OFFSET / AXIS1 / AXIS2 语义见实数层同名函数（本层只做 dtype 保持）。"
  (let* ((m (ensure-vt matrix))
         (dt (or dtype (vt-dtype m)))
         (d (vt-diagonal m :offset offset :axis1 axis1 :axis2 axis2))
         ;; 同实数层：对角线轴在末尾，沿 -1 收缩 → 保留其余轴
         (r (vt-sum d :axis -1 :dtype dt)))
    ;; :out 走 VT-CHECK-OUT 执行 H1–H5 硬校验（形状/dtype 精确匹配、可写）。
    (if out (progn (vt-copy-into (vt-check-out out (vt-shape r) dt
                                               :op-name "vt-trace")
                                 r)
                   out)
        r)))


;;; ==================================================================
;;; 11. 范数（必然实数，§16.7）
;;; ==================================================================

(defun %cx-op-norm (vt &key axis keepdims dtype out)
  "l2 范数（欧几里得范数）。

   复数（§16.7）：范数 = sqrt(Σ|z|²)，**结果恒为实数**
   （complex128 → float64、complex64 → float32）。
   实数路径不变（整数 → float64）。:out 契约同 vt-+。"
  (let ((in (ensure-vt vt)))
    (let* ((dt (or dtype (vt-real-dtype-of (vt-dtype in)))))
      (when (vt-complex-dtype-p dt)
        (error "vt-norm: 复数范数的结果 dtype 必须是实数类型，收到 ~a" dt))
      (let* ((sq (vt-square (vt-abs in)))
             ;; SQ 是实数张量（abs/square 的结果），直接走 vt-sum 的实数分支。
             ;; 原先经 (%cx-orig 'vt-sum) 取「原实现」—— 那是覆盖式架构才需要的，
             ;; 现在 vt-sum 自己就是单一 DEFUN，分派判据看到实数即原路返回。
             (ss (vt-sum sq :axis axis :keepdims keepdims :dtype dt)))
        (vt-sqrt ss :out out :dtype dt)))))

;;; ==================================================================
;;; 12. 未覆盖函数的确定性报错（§16.11）
;;; ==================================================================

;; 复数线代（det/inv/solve/lu/cholesky/qr/svd/eig/pinv/lstsq/
;; matrix-rank/matrix-power）已由 src/complex-linalg.lisp 实现。
;; vt-cond 复用 vt-svd + vt-inv，随之自动可用，故也不再列入拒绝清单。
;; 详见 CONVENTIONS §16.19。

;; vt-einsum 支持复数（complex64/complex128）；三类快路径同样走复数内核（§16.21）：
;;   · 逐元素 "ij,ij->ij"    → vt-map（元素类型无关）
;;   · 全收缩 "i,i->"        → %CX-EINSUM-DOT
;;   · GEMM/BMM "...ij,...jk->...ik" → %CX-GEMM-STRIDED
;; 全部通过 *CX-EINSUM-GEMM-FN* / *CX-EINSUM-DOT-FN* 钩子注册（linalg.lisp
;; 先编译，不能直接引用复数层）。钩子为 NIL 时自动回落到通用累加状态机。

;;; ==================================================================
;;; 13. 加载期自检（§10.1 L1/L2）
;;; ==================================================================

(defun %cx-self-check ()
  "复数层加载后自检：dtype 视图、提升规则、核心语义三点回归网。
   失败即中断加载（基础设施失效比功能失效危险）。"
  (flet ((is (got want what)
           (unless (equal got want)
             (error "complex self-check failed: ~a => ~a, want ~a" what got want))))
    (is (vt-dtype->lisp-type :complex128) '(complex double-float) "lisp-type c128")
    (is (vt-itemsize (make-vt nil 0 :dtype :complex64)) 8 "itemsize c64")
    (is (vt-promote-type :complex64 :int16) :complex64 "promote c64+i16")
    (is (vt-promote-type :complex64 :int32) :complex128 "promote c64+i32")
    (is (vt-promote-type :complex64 :float64) :complex128 "promote c64+f64")
    (is (vt-promote-type :complex64 :complex128) :complex128 "promote c64+c128")
    (is (vt-to-list (vt-abs (ensure-vt (list (complex 3.0d0 4.0d0)))))
        (list 5.0d0) "abs")
    (is (vt-dtype (vt-abs (ensure-vt (list (complex 3.0d0 4.0d0))))) :float64 "abs dtype")
    (is (vt-dtype (vt-sum (ensure-vt (list (complex 3.0d0 4.0d0))))) :complex128 "sum dtype")
    (is (vt-to-list (vt-< (ensure-vt (list (complex 1.0d0 2.0d0)))
                          (ensure-vt (list (complex 2.0d0 -1.0d0)))))
        (list 1) "< lex"))
  t)

(eval-when (:load-toplevel :execute)
  (%cx-self-check))
