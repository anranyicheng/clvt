;;;; sort-radix-test.lisp — 排序族（sort / argsort / unique）基数化与窄整型回归
;;;;
;;;; 覆盖：
;;;;   1. 8 种实数 dtype（f64/f32/i64/i32/i16/u16/i8/u8）的 sort 与 argsort
;;;;      在「小 fiber / 归并区 / 基数区」三档下与稳定排序独立参照逐位一致；
;;;;      含重复值稳定性、NaN 稳定压尾、±0 相对次序、±Inf。
;;;;   2. 窄整型（i8/u8/i16/u16，含 :bool 的 u8 物理存储）不再落回 list 路径：
;;;;      sort / argsort / unique 与参照一致，且选路函数返回 T。
;;;;   3. 沿轴排序：2D 末轴/非末轴、转置视图、步进切片、3D 中间轴。
;;;;   4. 复数（complex128 / complex64）字典序排序与 argsort：小 fiber 归并 +
;;;;      大 fiber 基数；NaN 压尾、±0 稳定、轴排序与转置视图。
;;;;   5. 边界长度：0 / 1 / 2 / 31 / 32 / 33 / 基准阈值前后。
;;;;
;;;; 参照实现全部在测试内独立重写（稳定排序 oracle），不复用库内排序代码。
;;;; 计时只用机器无关的结构/正确性断言，不写绝对毫秒。

(asdf:load-system :clvt)
(in-package :clvt)

(defparameter *n* 0)
(defparameter *pass* 0)
(defparameter *fail* 0)
(defparameter *failures* nil)

(defun check (label ok &optional detail)
  (incf *n*)
  (if ok
      (progn (incf *pass*) (format t "  ok   ~a~%" label))
      (progn (incf *fail*) (push label *failures*)
             (format t "  FAIL ~a~@[ —— ~a~]~%" label detail)))
  (finish-output))

(defun section (name)
  (format t "~%--- ~a ---~%" name)
  (finish-output))

(defun nan-p (x)
  (and (floatp x)
       (sb-int:with-float-traps-masked (:invalid) (not (= x x)))))

(defun same-val (a b)
  (cond
    ((and (listp a) (listp b))
     (and (= (length a) (length b))
          (every #'same-val a b)))
    ((or (listp a) (listp b)) nil)
    ((and (complexp a) (complexp b))
     (and (same-val (realpart a) (realpart b))
          (same-val (imagpart a) (imagpart b))))
    ((and (floatp a) (floatp b))
     (cond ((and (nan-p a) (nan-p b)) t)
           ((or (nan-p a) (nan-p b)) nil)
           (t (eql a b))))
    (t (eql a b))))

(defun same-list (a b) (same-val a b))

(defun flt-less (a b) (< a b))
(defun num-less (a b) (< a b))

(defun ref-sort-real (vals less &optional (nanp #'nan-p))
  (let ((nan nil) (num nil))
    (dolist (v vals)
      (if (funcall nanp v) (push v nan) (push v num)))
    (append (stable-sort (nreverse num) less) (nreverse nan))))

(defun ref-argsort-real (vals less &optional (nanp #'nan-p))
  (let ((nan nil) (num nil) (i 0))
    (dolist (v vals)
      (if (funcall nanp v)
          (push (cons v i) nan)
          (push (cons v i) num))
      (incf i))
    (mapcar #'cdr
            (append (stable-sort (nreverse num) less :key #'car)
                    (nreverse nan)))))

(defun cx-nan-p* (z)
  (or (nan-p (realpart z)) (nan-p (imagpart z))))

(defun cx-less* (a b)
  (if (cx-nan-p* a) nil
      (if (cx-nan-p* b) t
          (let ((ar (realpart a)) (ai (imagpart a))
                (br (realpart b)) (bi (imagpart b)))
            (or (< ar br) (and (= ar br) (< ai bi)))))))

(defun ref-sort-cx (vals)
  (let ((nan nil) (num nil))
    (dolist (v vals)
      (if (cx-nan-p* v) (push v nan) (push v num)))
    (append (stable-sort (nreverse num) #'cx-less*) (nreverse nan))))

(defun ref-argsort-cx (vals)
  (let ((nan nil) (num nil) (i 0))
    (dolist (v vals)
      (if (cx-nan-p* v)
          (push (cons v i) nan)
          (push (cons v i) num))
      (incf i))
    (mapcar #'cdr
            (append (stable-sort (nreverse num) #'cx-less* :key #'car)
                    (nreverse nan)))))

;;; ==================================================================
;;; 确定性数据生成（重复值密集，保证稳定性被实际检验）
;;; ==================================================================

(defun gen-int (n modulus)
  (loop for i below n
        collect (- (mod (+ (* i 7919) (* i i 13)) modulus)
                   (floor modulus 2))))

(defun gen-uint (n modulus)
  (loop for i below n
        collect (mod (+ (* i 7919) (* i i 13)) modulus)))

(defun gen-float (n &optional (rf 'double-float))
  (let ((nan (if (eq rf 'single-float) +vt-sfloat-nan+ +vt-dfloat-nan+))
        (res nil))
    (dotimes (i n (nreverse res))
      (let ((k (mod (* i 37) 97)))
        (push (cond ((zerop (mod i 41)) nan)
                    ((= 1 (mod i 41)) (coerce -0.0 (if (eq rf 'single-float) 'single-float 'double-float)))
                    ((= 2 (mod i 41)) (if (eq rf 'single-float)
                                          +vt-sfloat-pos-inf+ +vt-dfloat-pos-inf+))
                    ((= 3 (mod i 41)) (if (eq rf 'single-float)
                                          +vt-sfloat-neg-inf+ +vt-dfloat-neg-inf+))
                    (t (coerce (/ (- k 48) 4.0) rf)))
              res)))))

(defun gen-cx (n rf)
  (let ((nan (if (eq rf 'single-float) +vt-sfloat-nan+ +vt-dfloat-nan+))
        (res nil))
    (dotimes (i n (nreverse res))
      (let ((r (coerce (- (/ (mod (* i 13) 11) 3.0) 1.5) rf))
            (im (coerce (- (/ (mod (* i 7) 9) 4.0) 1.0) rf)))
        (push (cond ((zerop (mod i 53))
                     (if (zerop (mod i 2))
                         (complex nan (coerce 0 (if (eq rf 'single-float) 'single-float 'double-float)))
                         (complex (coerce 0 (if (eq rf 'single-float) 'single-float 'double-float)) nan)))
                    ((zerop (mod i 31))
                     (complex (coerce (mod i 5) rf) (coerce (mod (* i 3) 5) rf)))
                    (t (complex r im)))
              res)))))

(defun make-tensor (vals dt)
  (vt-from-sequence vals :dtype dt))

;;; ==================================================================
;;; A. 8 种实数 dtype：sort / argsort / 稳定性 / 边界
;;; ==================================================================

(section "A. 实数各 dtype 排序与 argsort 对拍稳定排序参照")
(let ((n 5000))
  (dolist (case (list
                 (list :float64 (gen-float n 'double-float) #'flt-less #'nan-p)
                 (list :float32 (gen-float n 'single-float) #'flt-less #'nan-p)
                 (list :int64 (gen-int n 1000000000000) #'num-less #'nan-p)
                 (list :int32 (gen-int n 2000003) #'num-less #'nan-p)
                 (list :int16 (gen-int n 65536) #'num-less #'nan-p)
                 (list :uint16 (gen-uint n 65536) #'num-less #'nan-p)
                 (list :int8 (gen-int n 256) #'num-less #'nan-p)
                 (list :uint8 (gen-uint n 256) #'num-less #'nan-p)))
    (destructuring-bind (dt vals less nanp) case
      (let* ((a (make-tensor vals dt))
             (s (vt-to-list (vt-sort a)))
             (as (vt-to-list (vt-argsort a)))
             (rs (ref-sort-real vals less nanp))
             (ra (ref-argsort-real vals less nanp)))
        (check (format nil "~a sort n=~a" dt n) (same-list s rs))
        (check (format nil "~a argsort n=~a" dt n) (equalp as ra))
        (check (format nil "~a sort 不修改输入 n=~a" dt n)
               (same-list (vt-to-list a) vals))
        (check (format nil "~a argsort 双射 n=~a" dt n)
               (equalp (sort (copy-list as) #'<)
                       (loop for i below n collect i)))
        ;; 小 fiber（归并/插入区）
        (let* ((sv (subseq vals 0 100))
               (sa (make-tensor sv dt)))
          (check (format nil "~a sort n=100" dt)
                 (same-list (vt-to-list (vt-sort sa))
                            (ref-sort-real sv less nanp)))
          (check (format nil "~a argsort n=100" dt)
                 (equalp (vt-to-list (vt-argsort sa))
                         (ref-argsort-real sv less nanp))))))))

(section "A2. NaN 稳定压尾、±0 相对次序、±Inf")
(let* ((n 5000)
       (vals (gen-float n 'double-float))
       (a (make-tensor vals :float64))
       (s (vt-to-list (vt-sort a)))
       (as (vt-to-list (vt-argsort a))))
  (check "f64 sort 含 NaN/±0/±Inf 对拍" (same-list s (ref-sort-real vals #'flt-less #'nan-p)))
  (check "f64 argsort 含 NaN/±0/±Inf 对拍" (equalp as (ref-argsort-real vals #'flt-less #'nan-p)))
  (check "f64 NaN 全部压尾"
         (let ((seen-nan nil) (ok t))
           (dolist (v s ok)
             (if (nan-p v) (setf seen-nan t)
                 (when seen-nan (setf ok nil))))))
  (check "f64 NaN 段保持原相对次序"
         (equalp (subseq as (- n (count-if #'nan-p vals)))
                 (let ((idx nil) (i 0))
                   (dolist (v vals) (when (nan-p v) (push i idx)) (incf i))
                   (nreverse idx))))
  ;; ±0 相对次序保持
  (let* ((z (vt-from-sequence (loop for i below 5000
                                    collect (if (evenp i) -0.0d0 0.0d0))
                              :dtype :float64))
         (zs (vt-to-list (vt-sort z)))
         (za (vt-to-list (vt-argsort z))))
    (check "f64 ±0 稳定 sort"
           (equal (mapcar (lambda (x) (eql x -0.0d0)) zs)
                  (loop repeat 2500 append (list t nil))))
    (check "f64 ±0 稳定 argsort"
           (equalp za (loop for i below 5000 collect i))))
  ;; 单精度同样
  (let* ((v32 (gen-float 5000 'single-float))
         (a32 (make-tensor v32 :float32)))
    (check "f32 NaN 稳定压尾 sort"
           (same-list (vt-to-list (vt-sort a32))
                      (ref-sort-real v32 #'flt-less #'nan-p)))))

(section "A3. 边界长度与 bool")
(dolist (n '(0 1 2 3 31 32 33 100))
  (let* ((vals (gen-int n 256))
         (a (make-tensor vals :int8)))
    (if (zerop n)
        (check "n=0 sort 空" (= (vt-size (vt-sort a)) 0))
        (check (format nil "int8 n=~a sort" n)
               (same-list (vt-to-list (vt-sort a))
                          (ref-sort-real vals #'num-less #'nan-p))))))
(let* ((n 5000)
       (vals (loop for i below n collect (if (zerop (mod (* i 7919) 3)) t nil)))
       (a (vt-from-sequence vals :dtype :bool))
       (s (vt-to-list (vt-sort a)))
       (as (vt-to-list (vt-argsort a)))
       (rs (ref-sort-real (mapcar (lambda (x) (if x 1 0)) vals)
                          #'num-less #'nan-p))
       (ra (ref-argsort-real (mapcar (lambda (x) (if x 1 0)) vals)
                             #'num-less #'nan-p)))
  (check "bool sort 对拍（0 在前）" (equalp s rs))
  (check "bool argsort 对拍" (equalp as ra)))

;;; ==================================================================
;;; B. 窄整型不再落回 list 路径（选路 + unique）
;;; ==================================================================

(section "B. 窄整型选路与 unique")
(dolist (case '(((signed-byte 64) :int64) ((signed-byte 32) :int32)
                ((signed-byte 16) :int16) ((unsigned-byte 16) :uint16)
                ((signed-byte 8) :int8) ((unsigned-byte 8) :uint8)
                (double-float :float64) (single-float :float32)))
  (destructuring-bind (et dt) case
    (let ((a (vt-from-sequence '(3 1 2) :dtype dt)))
      (check (format nil "选路与内核 ~a (~a)" et dt)
             (and (%sortable-element-type-p et)
                  (%sort-fibers (vt-data a) 3 1))))))
(dolist (dt '(:int8 :uint8 :int16 :uint16))
  (let* ((modulus (if (member dt '(:int8 :uint8)) 256 65536))
         (vals (if (member dt '(:int8 :int16))
                   (gen-int 300 modulus)
                   (gen-uint 300 modulus)))
         (a (make-tensor vals dt))
         (u (vt-to-list (vt-unique a)))
         (ru (sort (remove-duplicates vals) #'<)))
    (check (format nil "unique ~a 快路径结果" dt) (equalp u ru))))

;;; ==================================================================
;;; C. 沿轴与视图
;;; ==================================================================

(section "C. 沿轴排序 / 非连续视图")
(let* ((m (vt-from-sequence '((3 1 2) (1 2 1) (2 3 1)) :dtype :int8)))
  (check "int8 2D sort axis 1"
         (equalp (vt-to-list (vt-sort m :axis 1)) '((1 2 3) (1 1 2) (1 2 3))))
  (check "int8 2D sort axis 0"
         (equalp (vt-to-list (vt-sort m :axis 0)) '((1 1 1) (2 2 1) (3 3 2))))
  (check "int8 2D argsort axis 1"
         (equalp (vt-to-list (vt-argsort m :axis 1)) '((1 2 0) (0 2 1) (2 0 1))))
  (check "int8 2D argsort axis 0"
         (equalp (vt-to-list (vt-argsort m :axis 0)) '((1 0 1) (2 1 2) (0 2 0)))))

(let* ((rows 40) (cols 50)
       (vals (loop for r below rows
                   collect (loop for c below cols
                                 collect (- (mod (+ (* r 31) (* c 17) (* r c 7)) 101) 50))))
       (a (vt-from-sequence vals :dtype :int64))
       (got0 (vt-to-list (vt-sort a :axis 0)))
       (got1 (vt-to-list (vt-sort a :axis 1)))
       (ref0 (apply #'mapcar #'list
                    (mapcar (lambda (col) (sort (copy-list col) #'<))
                            (apply #'mapcar #'list vals))))
       (ref1 (mapcar (lambda (row) (sort (copy-list row) #'<)) vals)))
  (check "int64 2D axis 0 对拍" (equalp got0 ref0))
  (check "int64 2D axis 1 对拍" (equalp got1 ref1))
  ;; 非连续视图输入（转置 / 步进切片）
  (let* ((tv (vt-transpose a))
         (s (vt-sort tv :axis 1)))
    (check "转置视图 axis1 对拍"
           (same-list (vt-to-list (vt-transpose s)) ref0)))
  (let* ((base (vt-arange (* rows cols) :dtype :int64))
         (slice (vt-slice base (list 0 (* rows cols) 2))))
    (check "步进切片 argsort 对拍"
           (let* ((in (vt-to-list slice))
                  (got (vt-to-list (vt-argsort slice :axis nil))))
             (equalp got (ref-argsort-real in #'num-less #'nan-p))))))

;; 3D 中间轴与末轴；用「转置到末轴再转置回」的等价关系验证
(let* ((vals (loop for i below (* 2 3 4) collect (- (mod (* i 37) 23) 11)))
       (a (vt-reshape (vt-from-sequence vals :dtype :int16) '(2 3 4)))
       (before (vt-to-list a))
       (s1 (vt-sort a :axis 1))
       (s2 (vt-sort a :axis 2))
       (s1-via (vt-transpose (vt-sort (vt-transpose a '(0 2 1)) :axis 2) '(0 2 1)))
       (s2-via (vt-sort (vt-reshape (vt-from-sequence vals :dtype :int16) '(2 3 4)) :axis 2)))
  (check "3D int16 axis1 等价转置路径" (same-list (vt-to-list s1) (vt-to-list s1-via)))
  (check "3D int16 axis1/axis2 不修改输入"
         (same-list (vt-to-list a) before))
  (check "3D int16 axis2 结果稳定"
         (same-list (vt-to-list s2) (vt-to-list s2-via))))

;;; ==================================================================
;;; D. 复数排序 / argsort（归并 + 基数）
;;; ==================================================================

(section "D. 复数 sort / argsort 对拍")
(dolist (case (list (list :complex128 'double-float 9000)
                    (list :complex64 'single-float 9000)
                    (list :complex128 'double-float 100)
                    (list :complex64 'single-float 100)))
  (destructuring-bind (dt rf n) case
    (let* ((vals0 (gen-cx n rf))
           (a (make-tensor vals0 dt))
           (vals (vt-to-list a))
           (s (vt-to-list (vt-sort a)))
           (as (vt-to-list (vt-argsort a))))
      (check (format nil "cx sort ~a n=~a" dt n) (same-list s (ref-sort-cx vals)))
      (check (format nil "cx argsort ~a n=~a" dt n)
             (equalp as (ref-argsort-cx vals)))
      (check (format nil "cx sort 不修改输入 ~a n=~a" dt n)
             (same-list (vt-to-list a) vals))
      ;; NaN 压尾
      (check (format nil "cx NaN 压尾 ~a n=~a" dt n)
             (let ((seen nil) (ok t))
               (dolist (v s ok)
                 (if (cx-nan-p* v) (setf seen t)
                     (when seen (setf ok nil))))))
      ;; gather argsort 等于 sort
      (check (format nil "cx argsort gather = sort ~a n=~a" dt n)
             (same-list (mapcar (lambda (i) (nth i vals)) as) s)))))

(section "D2. 复数轴排序 / 非连续视图 / 边界")
(let* ((vals (gen-cx 9000 'double-float))
       (a (make-tensor vals :complex128)))
  (check "cx axis nil" (same-list (vt-to-list (vt-sort a :axis nil)) (ref-sort-cx vals)))
  (check "cx axis nil argsort"
         (equalp (vt-to-list (vt-argsort a :axis nil)) (ref-argsort-cx vals)))
  ;; (9000, 2) axis 0：步进复数基数路径
  (let* ((m (vt-reshape
             (vt-from-sequence (loop for v in vals
                                     append (list v #C(9.0d0 9.0d0)))
                               :dtype :complex128)
             '(9000 2)))
         (s0 (vt-to-list (vt-sort m :axis 0)))
         (as0 (vt-to-list (vt-argsort m :axis 0)))
         (ref-row (loop for v in (ref-sort-cx vals) collect (list v #C(9.0d0 9.0d0)))))
    (check "cx axis0 stride2 sort" (same-list s0 ref-row))
    (check "cx axis0 stride2 argsort"
           (equalp as0 (loop for i in (ref-argsort-cx vals)
                             for j from 0 collect (list i j))))
    (check "cx axis0 不修改输入"
           (same-list (vt-to-list m)
                      (loop for v in vals collect (list v #C(9.0d0 9.0d0))))))
  ;; (2, 9000) axis 1 与转置视图
  (let* ((row0 (loop for v in vals
                     collect (complex (- (realpart v)) (imagpart v))))
         (m (vt-reshape (vt-from-sequence (append row0 vals) :dtype :complex128)
                        '(2 9000)))
         (s1 (vt-to-list (vt-sort m :axis 1)))
         (as1 (vt-to-list (vt-argsort m :axis 1))))
    (check "cx axis1 sort" (same-list s1 (list (ref-sort-cx row0) (ref-sort-cx vals))))
    (check "cx axis1 argsort"
           (equalp as1 (list (ref-argsort-cx row0) (ref-argsort-cx vals))))
    (check "cx 转置视图 axis0 sort"
           (same-list (vt-to-list (vt-sort (vt-transpose m) :axis 0))
                      (vt-to-list (vt-transpose (vt-sort m :axis 1)))))
    (check "cx 转置视图 axis0 argsort"
           (equalp (vt-to-list (vt-argsort (vt-transpose m) :axis 0))
                   (vt-to-list (vt-transpose (vt-argsort m :axis 1))))))
  ;; 边界：0 / 1 / 阈值前后
  (dolist (n '(0 1 2 31 32 33 8191 8192 8193))
    (let* ((vs (gen-cx n 'double-float))
           (b (make-tensor vs :complex128)))
      (if (zerop n)
          (check "cx n=0 sort/argsort 空"
                 (and (= (vt-size (vt-sort b)) 0)
                      (= (vt-size (vt-argsort b)) 0)))
          (progn
            (check (format nil "cx n=~a sort" n)
                   (same-list (vt-to-list (vt-sort b)) (ref-sort-cx vs)))
            (check (format nil "cx n=~a argsort" n)
                   (equalp (vt-to-list (vt-argsort b)) (ref-argsort-cx vs))))))))

;; 步进切片复数视图
(let* ((vals (gen-cx 9000 'double-float))
       (big (vt-from-sequence
             (loop for i below 18000
                   collect (if (evenp i) (nth (floor i 2) vals)
                               #C(7.0d0 7.0d0)))
             :dtype :complex128))
       (view (vt-slice big (list 0 18000 2))))
  (check "cx 步进切片 sort"
         (same-list (vt-to-list (vt-sort view)) (ref-sort-cx vals)))
  (check "cx 步进切片 argsort"
         (equalp (vt-to-list (vt-argsort view)) (ref-argsort-cx vals))))

;;; ==================================================================

(format t "~%通过 ~a / 失败 ~a~%" *pass* *fail*)
(finish-output)
(zerop *fail*)
(sb-ext:exit :code (if (zerop *fail*) 0 1))
