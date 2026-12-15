;;;; creation.lisp — 张量创建

(in-package :clvt)

(defun vt-zeros (shape &key (dtype :float64))
  "创建全 0 张量。SHAPE 为维度列表（NIL 表示 0 维标量）。"
  (make-vt shape 0 :dtype dtype))

(defun vt-ones (shape &key (dtype :float64))
  "创建全 1 张量。SHAPE 为维度列表（NIL 表示 0 维标量）。"
  (make-vt shape 1 :dtype dtype))

(defun vt-const (shape value &key (dtype :float64))
  "创建以 VALUE 填充的张量。等价 numpy.full(shape, value)。"
  (make-vt shape value :dtype dtype))

(defun vt-full (shape fill-value &key (dtype nil))
  "创建以 FILL-VALUE 填充的张量（对标 numpy.full）。

   DTYPE 缺省时（v0.5.x 修复）：FILL-VALUE 是复数 → :complex128，否则
   :float64（保持原有「实数填充默认 float64」的行为，不按整数推断，
   以免 (vt-full s 3) 从 float64 变成 int64）。
   旧实现把缺省值写死成 :float64，于是 (vt-full s #C(3 1)) 静默丢虚部。"
  (make-vt shape fill-value
           :dtype (or dtype (if (complexp fill-value) :complex128 :float64))))

(defun vt-empty (shape &key (dtype :float64))
  "创建「未初始化」张量（对标 numpy.empty）。本库以 0 填充，故与 vt-zeros 等价。"
  (vt-zeros shape :dtype dtype))

(defun vt-zeros-like (vt &key dtype)
  "创建与 VT 形状/（缺省）dtype 相同的全 0 张量（对标 numpy.zeros_like）。"
  (vt-zeros (vt-shape vt) :dtype (or dtype (vt-dtype vt))))

(defun vt-ones-like (vt &key dtype)
  "创建与 VT 形状/（缺省）dtype 相同的全 1 张量（对标 numpy.ones_like）。"
  (vt-ones (vt-shape vt) :dtype (or dtype (vt-dtype vt))))

(defun vt-full-like (vt fill-value &key dtype)
  "创建与 VT 形状/（缺省）dtype 相同、以 FILL-VALUE 填充的张量（对标 numpy.full_like）。"
  (vt-full (vt-shape vt) fill-value :dtype (or dtype (vt-dtype vt))))

(defun vt-empty-like (vt &key dtype)
  "创建与 VT 形状/（缺省）dtype 相同的未初始化张量（本库以 0 填充）。"
  (vt-empty (vt-shape vt) :dtype (or dtype (vt-dtype vt))))

(defun vt-identity (n &key (dtype :float64))
  "创建 N×N 单位阵（对标 numpy.identity）。等价 (vt-eye n :dtype dtype)。

缺省 dtype 为 :float64；若显式传入，则必须是合法 dtype 符号。
修复：原先 `&key dtype` 未给缺省值时 dtype 为 NIL，直接下传 vt-eye 会
触发 `NIL fell through ECASE expression`，故此处对齐 vt-eye 的缺省值。"
  (vt-eye n :dtype dtype))

(defun vt-eye (rows &key (cols rows) (k 0) (value 1) (dtype :float64))
  "创建单位/对角矩阵，对标 NumPy np.eye。"
  (declare (type fixnum rows cols k))
  (let* ((shape (list rows cols))
         (lisp-type (vt-dtype->lisp-type dtype))
         (data (make-array (* rows cols) :element-type lisp-type
                                          :initial-element (coerce 0 lisp-type)))
         (res (%make-vt :data data :shape shape
                        :strides (vt-compute-strides shape)
                        :offset 0 :dtype dtype)))
    (let* ((row-stride (first (vt-strides res)))
           (col-stride (second (vt-strides res)))
           (r-start (max 0 (- k)))
           (c-start (max 0 k))
           (diag-len (max 0 (min (- rows r-start)
				 (- cols c-start)))))
      (when (> diag-len 0)
        (let ((start-offset (+ (* r-start row-stride)
			       (* c-start col-stride))))
          (loop for i fixnum from 0 below diag-len
                for offset fixnum = start-offset
		  then (+ offset row-stride col-stride)
                do (setf (aref data offset) (vt-cast value dtype)))))
      res)))

(defun vt-arange (total-num &key (start 0) (step 1) (dtype :float64))
  "创建包含 total-num 个元素的等差数列一维张量。

优化：按 dtype 特化填充循环，避免逐元素 vt-cast 的 ecase 分派开销。"
  (declare (fixnum total-num))
  (when (and (numberp step) (zerop step))
    (error "vt-arange: step 不能为 0"))
  (let* ((data (make-array total-num :element-type (vt-dtype->lisp-type dtype)))
         (shape (list total-num)))
    ;; 类型声明（性能）：DATA 的元素类型由运行时 DTYPE 决定，ECASE 并不会
    ;; 让编译器收窄它的类型 —— 于是所有填充循环里的 AREF/SETF 都退化为
    ;; 泛型二维分派（实测比特化访问慢约 20x，1M 元素 3.4ms vs numpy 0.27ms）。
    ;; 下面把「数组变量」与「起值/步长/长度」一并声明进分支，循环体才
    ;; 能编译成机器指令。语义（含整数回绕语义 §9.1）完全不变。
    (macrolet ((fill-float (lt)
                 `(let ((dv (the (simple-array ,lt (*)) data))
                        (s (coerce start ',lt))
                        (d (coerce step ',lt))
                        (n (the fixnum total-num)))
                    (declare (type (simple-array ,lt (*)) dv)
                             (type ,lt s d)
                             (type fixnum n))
                    (loop for i fixnum below n
                          do (setf (aref dv i) (+ s (* d (coerce i ',lt)))))))
               (fill-int (lt wrap)
                 `(let ((dv (the (simple-array ,lt (*)) data))
                        (s (the fixnum (truncate start)))
                        (d (the fixnum (truncate step)))
                        (n (the fixnum total-num)))
                    (declare (type (simple-array ,lt (*)) dv)
                             (type fixnum s d n))
                    (loop for i fixnum below n
                          do (setf (aref dv i) (,wrap (+ s (* i d))))))))
      (ecase dtype
        (:float64 (fill-float double-float))
        (:float32 (fill-float single-float))
        ((:int64 :int32)
         ;; 与 int16/int8/uint 路径一致：溢出按 NumPy 语义回绕（§9.2），
         ;; 避免大参数下 (setf aref) 触发数组元素类型错误
         (if (eq dtype :int64)
             (fill-int (signed-byte 64) %wrap-int64)
             (fill-int (signed-byte 32) %wrap-int32)))
        (:int16  (fill-int (signed-byte 16) %wrap-int16))
        (:int8   (fill-int (signed-byte 8)  %wrap-int8))
        (:uint8  (fill-int (unsigned-byte 8)  %wrap-uint8))
        ;; :bool 与 :uint8 共用物理存储，但写入前必须真值化（§17.1）：
        ;; `(vt-arange 3 :dtype :bool)` 要给 [0 1 1]（= numpy 的
        ;; [False True True]），而不是 [0 1 2] 这种「布尔数组里出现 2」。
        (:bool   (fill-int (unsigned-byte 8) %bool-flag))
        (:uint16 (fill-int (unsigned-byte 16) %wrap-uint16))))
    (%make-vt :data data :shape shape :strides (vt-compute-strides shape)
              :offset 0 :dtype dtype)))

(defun vt-linspace (start end num &key (endpoint t) (dtype :float64))
  "创建线性间隔数组，对标 numpy.linspace。

优化：按 dtype 特化填充循环，避免逐元素 vt-cast 的 ecase 分派开销。

NUM = 0 返回形状 (0) 的空张量（对标 np.linspace 的 num=0：采样点为空是
合法请求，不是错误）；NUM < 0 仍报错。"
  (when (minusp num) (error "num 必须 >= 0，当前值为 ~d" num))
  (when (zerop num)
    (return-from vt-linspace (vt-zeros (list 0) :dtype dtype)))
  (when (= num 1)
    (return-from vt-linspace
      (make-vt (list 1) (vt-cast start dtype) :dtype dtype)))
  (let* ((div (if endpoint (1- num) num))
         (step (/ (- end start) div)))
    (let ((data (make-array num :element-type (vt-dtype->lisp-type dtype))))
      ;; 类型声明（性能）：同 vt-arange —— DATA 的元素类型是运行期值，
      ;; 不显式声明则填充循环全部退化为泛型 aref/setf（慢约 20x）。
      (macrolet ((fill-float (lt cast-out)
                   `(let ((dv (the (simple-array ,lt (*)) data))
                          (s (coerce start 'double-float))
                          (d (coerce step 'double-float))
                          (n (the fixnum num)))
                      (declare (type (simple-array ,lt (*)) dv)
                               (type double-float s d)
                               (type fixnum n))
                      (loop for i fixnum below n
                            do (setf (aref dv i)
                                     ,(if cast-out
                                          `(coerce (+ s (* d (coerce i 'double-float)))
                                                   ',lt)
                                          `(+ s (* d (coerce i 'double-float))))))))
                 (fill-int (lt)
                   `(let ((dv (the (simple-array ,lt (*)) data))
                          (st (coerce start 'double-float))
                          (sp (coerce step 'double-float))
                          (n (the fixnum num)))
                      (declare (type (simple-array ,lt (*)) dv)
                               (type double-float st sp)
                               (type fixnum n))
                      (loop for i fixnum below n
                            do (setf (aref dv i)
                                     (vt-cast (+ st (* i sp)) dtype))))))
        (ecase dtype
          (:float64 (fill-float double-float nil))
          ;; 与 NumPy 一致：float32 linspace 以 double 精度计算后舍入存储，
          ;; 避免长序列的 float32 累积漂移
          (:float32 (fill-float single-float t))
          (:int64  (fill-int (signed-byte 64)))
          (:int32  (fill-int (signed-byte 32)))
          (:int16  (fill-int (signed-byte 16)))
          (:int8   (fill-int (signed-byte 8)))
          (:uint8  (fill-int (unsigned-byte 8)))
          (:bool   (fill-int (unsigned-byte 8)))
          (:uint16 (fill-int (unsigned-byte 16)))))
      (when endpoint
        (setf (aref data (1- num)) (vt-cast end dtype)))
      (%make-vt :data data :shape (list num) :strides '(1) :offset 0 :dtype dtype))))

(defun vt-logspace (start stop num &key (base 10.0d0) (endpoint t) (dtype :float64))
  "创建对数间隔的一维张量。"
  (vt-map (lambda (x) (expt base x))
          (vt-linspace start stop num :endpoint endpoint :dtype dtype)))

(defun %array-contains-complex-p (arr size)
  "ARR 的前 SIZE 个（行主序）元素里是否有复数。

   只在 CL 的 ARRAY-ELEMENT-TYPE 为 T 时才需要调用 —— 那时类型不携带
   任何信息：`(vector #c(1d0 2d0))` 造出的是 SIMPLE-VECTOR，元素类型就是 T，
   与 `(vector 1 2)` 无法区分。"
  (dotimes (i size nil)
    (when (complexp (row-major-aref arr i))
      (return t))))

(defun %from-array-fill (arr data size dtype lisp-type fast)
  "把 ARR（任意秩 CL 数组）按行主序的 SIZE 个元素写进 DATA。

   三条路，判据是「转换是否恒等」而不是「看起来像不像」：

     1. FAST：`COERCE`（调用方显式要求「不做安全转换」，可能抛类型错误）；
     2. 源数组元素类型 == 目标元素类型（且目标不是 `:bool`）：
        整段搬移（秩 1 用 `REPLACE`，其他秩按行主序逐元素 —— `REPLACE`
        只吃 SEQUENCE）。这是**恒等**转换，不再逐元素走转换函数；
     3. 其余：逐元素 `%VT-CAST-RAW`，浮点陷阱屏蔽在**循环外**做一次。

   第 2 条排除 `:bool` 是有语义的：`%VT-CAST-RAW` 对 `:bool` 做**真值化**
   （2 → 1），而字节拷贝会把 2 原样留下来，破坏 §17.1 的「布尔物理字节
   只能是 0/1」不变量。

   第 3 条不用 `VT-CAST` 的原因见 §7.4.13：那层 `WITH-FLOAT-SAFE` 展开成
   `SB-INT:WITH-FLOAT-TRAPS-MASKED`，每次进出读写一遍 FPU 控制字，本机实测
   216 ns/次；1M 元素的入口因此要花 250 ms 在「控制字搬运」上。
   两者是同一段 body（`:bool` 真值化 / 复数取实部 / 整数回绕），只是屏蔽
   的次数不同。"
  (declare (type fixnum size))
  (cond
    (fast
     (dotimes (i size)
       (setf (aref data i) (coerce (row-major-aref arr i) lisp-type))))
    ((and (not (eq dtype :bool))
          (equal (array-element-type arr) lisp-type))
     ;; 恒等转换：秩 1 时 REPLACE 走整段搬移；其他秩 **不能用 REPLACE** ——
     ;; CL 的 REPLACE 只接受 SEQUENCE，0 维数组会抛 TYPE-ERROR、多维数组
     ;; 也不是序列。按行主序逐元素搬，仍是恒等。
     (if (= (array-rank arr) 1)
         (replace data arr)
         (dotimes (i size)
           (setf (aref data i) (row-major-aref arr i)))))
    (t
     (with-float-safe
       (dotimes (i size)
         (setf (aref data i) (%vt-cast-raw (row-major-aref arr i) dtype))))))
  data)

(defun vt-from-array (arr &key (dtype nil) (fast nil))
  "从标准 CL 多维数组创建张量（保持维度）。
   fast t 意味着直接使用 coerce 转换，可能报错
        nil 则用 vt-cast 安全转换(默认)
   未显式指定 :dtype 时按数组元素类型精确推断（覆盖逻辑层 dtype 全集）：
   v0.3.5 修复——旧实现对 (signed-byte 16/8) 与 (unsigned-byte 8/16)
   数组一律静默提升为 :int32/:float64，违背 dtype 单一事实来源原则，
   现按最小精确类型推断（值域严格包含数组元素类型时才选用）。

   类型为 T 的数组（`(vector …)` / `#(…)` 字面量的元素类型都是 T）没有信息
   可依，此时**只有复数**按值扫一遍：`(vt-from-array (vector #c(1d0 2d0)))`
   曾落到兜底的 :float64 而静默丢虚部（与 v0.5.x 修的同一个坑，只是入口
   从「声明类型」换成了「无类型」）。非复数维持 :float64。

   执行层（CONVENTIONS §7.4.13）：元素搬运不再逐元素调 VT-CAST。
   源数组元素类型与目标完全一致时整段搬移（恒等转换，零转换开销）；
   其余情形逐元素走 `%VT-CAST-RAW`（与 VT-CAST 同一段 body，只是陷阱
   屏蔽提到循环外一次）。1M float64 实测 266ms → 7ms（其中约 6ms 是分配
   并首次触碰 8MB 目标数组，旧路径也要付这笔）。"
  (let* ((shape (array-dimensions arr))
         (size (vt-shape-to-size shape))
         (cl-etype (array-element-type arr))
         (infer (cond
                  ;; 复数数组（v0.5.x 修复）：旧实现的 cond 里没有 complex 分支，
                  ;; `(complex double-float)` 一路落到最后的 (t :float64)，
                  ;; 于是 (vt-from-array <复数数组>) 把虚部静默丢掉 ——
                  ;; 这是「数据入口」上的静默错值，比报错危险得多。
                  ;; 复数类型不是 double-float 的子类型，故顺序无关，但放最前更清楚。
                  ((subtypep cl-etype '(complex double-float)) :complex128)
                  ((subtypep cl-etype '(complex single-float)) :complex64)
                  ;; 窄类型优先：signed-byte 8 ⊂ 16 ⊂ 32 ⊂ 64，
                  ;; subtypep 判定"数组元素类型是某 dtype 值域的子集"，
                  ;; 最先匹配者即最小精确 dtype。
                  ((subtypep cl-etype 'double-float) :float64)
                      ((subtypep cl-etype 'single-float) :float32)
                  ((subtypep cl-etype '(signed-byte 8))   :int8)
                  ((subtypep cl-etype '(unsigned-byte 8))  :uint8)
                  ((subtypep cl-etype '(signed-byte 16))  :int16)
                  ((subtypep cl-etype '(unsigned-byte 16)) :uint16)
                      ((subtypep cl-etype '(signed-byte 32)) :int32)
                      ((subtypep cl-etype '(signed-byte 64)) :int64)
                      ((subtypep cl-etype 'fixnum) :int64)
                      ;; 元素类型是 T（SIMPLE-VECTOR / SIMPLE-ARRAY T）时
                      ;; 上面的 SUBTYPEP 全部为假，旧实现直接落到 :float64。
                      ;; 对 `(vector #c(1d0 2d0))` 这就是**静默丢虚部** ——
                      ;; 与 v0.5.x 修过的那条同一个坑，只是换成「类型不带信息」
                      ;; 的入口：当时只补了 (complex double-float) 声明分支。
                      ;; 这里按值扫一遍；非复数仍维持 :float64 的既有默认
                      ;; （改成按值推断整数会波及全库，见 §17.10.19 偏差表）。
                      (t (if (%array-contains-complex-p arr size) :complex128 :float64))))
         (final (or dtype infer))
	 (lisp-type (vt-dtype->lisp-type final))
         (data (make-array size :element-type lisp-type)))
    (%from-array-fill arr data size final lisp-type fast)
    (%make-vt :data data :shape shape :strides (vt-compute-strides shape)
              :offset 0 :dtype final)))

(defun vt-from-function (shape fn &key (dtype :float64))
  "根据函数创建张量：fn 接收索引列表并返回元素值。"
  (let* ((size (vt-shape-to-size shape))
         (data (make-array size :element-type (vt-dtype->lisp-type dtype)))
         (result (%make-vt :data data :shape shape
                           :strides (vt-compute-strides shape) :offset 0 :dtype dtype))
         (rank (length shape)))
    (labels ((recurse (depth indices flat-idx)
               (if (= depth rank)
                   (setf (aref data flat-idx) (vt-cast (funcall fn indices) dtype))
                   (let ((dim (nth depth shape))
			 (stride (nth depth (vt-strides result))))
                     (loop for i from 0 below dim
                           do (recurse (1+ depth) (append indices (list i))
                                       (+ flat-idx (* i stride))))))))
      (recurse 0 nil 0))
    result))

(defun vt-kron (a b)
  "Kronecker 积（对标 numpy.kron）。"
  (setf a (ensure-vt a) b (ensure-vt b))
  (let ((a-shape (vt-shape a))
	(b-shape (vt-shape b)))
    (when (null a-shape)
      (setf a-shape '(1)))
    (when (null b-shape)
      (setf b-shape '(1)))
    (let* ((nda (length a-shape))
	   (ndb (length b-shape))
           (max-ndim (max nda ndb))
           (a-pad (append (make-list (- max-ndim nda) :initial-element 1) a-shape))
           (b-pad (append (make-list (- max-ndim ndb) :initial-element 1) b-shape))
           (a-new '()) (b-new '()) (final '()))
      (loop for da in a-pad for db in b-pad
            do (push da a-new) (push 1 a-new)
               (push 1 b-new) (push db b-new)
               (push (* da db) final))
      (setf a-new (nreverse a-new))
      (setf b-new (nreverse b-new))
      (setf final (nreverse final))
      (let ((a-r (vt-reshape a a-new))
	    (b-r (vt-reshape b b-new)))
        (vt-view (vt-* a-r b-r) final)))))

(defun vt-meshgrid (vts-list &key (indexing :xy) (sparse nil) (copy t))
  "生成坐标网格（对标 numpy.meshgrid）。"
  (dolist (v vts-list)
    (assert (= (length (vt-shape v)) 1) (v) "meshgrid 输入必须为 1d"))
  (let* ((nd (length vts-list))
         (dims (mapcar (lambda (v) (first (vt-shape v))) vts-list))
         (output-shape (if (and (eq indexing :xy) (>= nd 2))
                           (let ((sh (copy-list dims)))
			     (rotatef (first sh) (second sh)) sh)
                           dims))
         (target-axes (if (and (eq indexing :xy) (>= nd 2))
                          (let ((axes (loop for i below nd collect i)))
                            (rotatef (first axes) (second axes)) axes)
                          (loop for i below nd collect i))))
    (labels ((sparse-shape (i)
               (loop for ax from 0 below nd
		     collect (if (= ax (nth i target-axes))
				 (nth i dims)
				 1))))
      (loop for i from 0 below nd for v in vts-list
            for src = (if copy (vt-copy v) v)
            for sp = (sparse-shape i)
            collect (if sparse
			(vt-reshape src sp)
                        (vt-broadcast-to (vt-reshape src sp) output-shape))))))
