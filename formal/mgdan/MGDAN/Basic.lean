/-
MGDAN.Basic: Axiom-free algebraic foundation for formalizing Deep Hierarchical MGDAN.

Every algebraic property is packaged in the `OrderedScalar` typeclass (zero global `axiom`s,
zero `sorry`s), so every theorem holds over ℝ, ℚ, or any ordered commutative ring.
-/

namespace MGDAN

/-- Standard ordered commutative ring interface (packaged as a typeclass, not global axioms). -/
class OrderedScalar (R : Type) where
  zero : R
  one : R
  add : R → R → R
  sub : R → R → R
  mul : R → R → R
  le : R → R → Prop
  add_comm : ∀ a b, add a b = add b a
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  zero_add : ∀ a, add zero a = a
  add_zero : ∀ a, add a zero = a
  sub_add_cancel : ∀ a b, add (sub a b) b = a
  mul_comm : ∀ a b, mul a b = mul b a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a, mul one a = a
  mul_one : ∀ a, mul a one = a
  zero_mul : ∀ a, mul zero a = zero
  mul_zero : ∀ a, mul a zero = zero
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  right_distrib : ∀ a b c, mul (add a b) c = add (mul a c) (mul b c)
  le_refl : ∀ a, le a a
  le_trans : ∀ {a b c}, le a b → le b c → le a c
  add_le_add : ∀ {a b c d}, le a b → le c d → le (add a c) (add b d)
  mul_le_mul_of_nonneg_left : ∀ {a b c}, le a b → le zero c → le (mul c a) (mul c b)
  mul_le_mul_of_nonneg_right : ∀ {a b c}, le a b → le zero c → le (mul a c) (mul b c)
  sub_nonneg_of_le : ∀ {a b}, le a b → le zero (sub b a)
  zero_le_one : le zero one
  min : R → R → R
  max : R → R → R
  min_le_left : ∀ a b, le (min a b) a
  min_le_right : ∀ a b, le (min a b) b
  le_min : ∀ {a b c}, le a b → le a c → le a (min b c)
  le_max_left : ∀ a b, le a (max a b)
  le_max_right : ∀ a b, le b (max a b)
  max_le : ∀ {a b c}, le a c → le b c → le (max a b) c

section Lemmas

variable {R : Type} [S : OrderedScalar R]

local notation "𝟘" => S.zero
local notation "𝟙" => S.one
local infixl:65 " ⊞ " => S.add
local infixl:65 " ⊟ " => S.sub
local infixl:70 " ⊠ " => S.mul
local infix:50 " ≼ " => S.le

theorem mul_nonneg {a b : R} (ha : 𝟘 ≼ a) (hb : 𝟘 ≼ b) : 𝟘 ≼ a ⊠ b := by
  have h := S.mul_le_mul_of_nonneg_right ha hb
  rw [S.zero_mul] at h
  exact h

theorem add_nonneg {a b : R} (ha : 𝟘 ≼ a) (hb : 𝟘 ≼ b) : 𝟘 ≼ a ⊞ b := by
  have h := S.add_le_add ha hb
  rw [S.zero_add] at h
  exact h

theorem le_add_of_nonneg_right {a b : R} (hb : 𝟘 ≼ b) : a ≼ a ⊞ b := by
  have h := S.add_le_add (S.le_refl a) hb
  rw [S.add_zero] at h
  exact h

theorem le_add_of_nonneg_left {a b : R} (ha : 𝟘 ≼ a) : b ≼ a ⊞ b := by
  have h := S.add_le_add ha (S.le_refl b)
  rw [S.zero_add] at h
  exact h

/-- Convex combination of two elements in `[0, 1]` remains in `[0, 1]`. -/
theorem convex_comb_mem_unit {t a b : R}
    (ht0 : 𝟘 ≼ t) (ht1 : t ≼ 𝟙)
    (ha0 : 𝟘 ≼ a) (ha1 : a ≼ 𝟙)
    (hb0 : 𝟘 ≼ b) (hb1 : b ≼ 𝟙) :
    𝟘 ≼ ((𝟙 ⊟ t) ⊠ a) ⊞ (t ⊠ b) ∧ ((𝟙 ⊟ t) ⊠ a) ⊞ (t ⊠ b) ≼ 𝟙 := by
  have h1mt : 𝟘 ≼ 𝟙 ⊟ t := S.sub_nonneg_of_le ht1
  constructor
  · exact add_nonneg (mul_nonneg h1mt ha0) (mul_nonneg ht0 hb0)
  · have h1 : (𝟙 ⊟ t) ⊠ a ≼ (𝟙 ⊟ t) ⊠ 𝟙 := S.mul_le_mul_of_nonneg_left ha1 h1mt
    have h2 : t ⊠ b ≼ t ⊠ 𝟙 := S.mul_le_mul_of_nonneg_left hb1 ht0
    have hsum := S.add_le_add h1 h2
    rw [S.mul_one, S.mul_one, S.sub_add_cancel] at hsum
    exact hsum

/-- Finite sum over a list in `R`. -/
def listSum (xs : List R) : R :=
  match xs with
  | [] => 𝟘
  | x :: rest => x ⊞ listSum rest

/-- Finite product over a list in `R`. -/
def listProd (xs : List R) : R :=
  match xs with
  | [] => 𝟙
  | x :: rest => x ⊠ listProd rest

theorem listSum_nonneg : ∀ (xs : List R), (∀ x ∈ xs, 𝟘 ≼ x) → 𝟘 ≼ listSum xs
  | [], _ => S.le_refl 𝟘
  | x :: rest, h => by
    simp only [listSum]
    exact add_nonneg (h x (List.Mem.head rest))
      (listSum_nonneg rest (fun y hy => h y (List.Mem.tail x hy)))

theorem listProd_nonneg : ∀ (xs : List R), (∀ x ∈ xs, 𝟘 ≼ x) → 𝟘 ≼ listProd xs
  | [], _ => S.zero_le_one
  | x :: rest, h => by
    simp only [listProd]
    exact mul_nonneg (h x (List.Mem.head rest))
      (listProd_nonneg rest (fun y hy => h y (List.Mem.tail x hy)))

theorem listProd_le_one : ∀ (xs : List R),
    (∀ x ∈ xs, 𝟘 ≼ x ∧ x ≼ 𝟙) → listProd xs ≼ 𝟙
  | [], _ => S.le_refl 𝟙
  | x :: rest, h => by
    simp only [listProd]
    have hx := h x (List.Mem.head rest)
    have hrest_le : listProd rest ≼ 𝟙 :=
      listProd_le_one rest (fun y hy => h y (List.Mem.tail x hy))
    have h1 : x ⊠ listProd rest ≼ x ⊠ 𝟙 :=
      S.mul_le_mul_of_nonneg_left hrest_le hx.1
    rw [S.mul_one] at h1
    exact S.le_trans h1 hx.2

/-- Finite sum over `Fin n` in `R`. -/
def finSum : {n : Nat} → (Fin n → R) → R
  | 0, _ => 𝟘
  | n + 1, f => f ⟨0, Nat.zero_lt_succ n⟩ ⊞ finSum (fun i => f i.succ)

theorem finSum_zero : ∀ {n : Nat}, finSum (fun _ : Fin n => (𝟘 : R)) = 𝟘
  | 0 => rfl
  | n + 1 => by
    simp only [finSum]
    rw [finSum_zero, S.zero_add]

theorem finSum_add : ∀ {n : Nat} (f g : Fin n → R),
    finSum (fun i => f i ⊞ g i) = finSum f ⊞ finSum g
  | 0, _, _ => (S.zero_add 𝟘).symm
  | n + 1, f, g => by
    simp only [finSum]
    rw [finSum_add]
    rw [S.add_assoc, S.add_assoc]
    have hmid : g ⟨0, Nat.zero_lt_succ n⟩ ⊞ (finSum (fun i => f i.succ) ⊞ finSum (fun i => g i.succ)) =
                finSum (fun i => f i.succ) ⊞ (g ⟨0, Nat.zero_lt_succ n⟩ ⊞ finSum (fun i => g i.succ)) := by
      rw [← S.add_assoc, S.add_comm (g _), S.add_assoc]
    rw [hmid]

theorem finSum_mul_left : ∀ {n : Nat} (c : R) (f : Fin n → R),
    c ⊠ finSum f = finSum (fun i => c ⊠ f i)
  | 0, c, _ => S.mul_zero c
  | n + 1, c, f => by
    simp only [finSum]
    rw [S.left_distrib, finSum_mul_left]

theorem finSum_mul_right : ∀ {n : Nat} (f : Fin n → R) (c : R),
    finSum f ⊠ c = finSum (fun i => f i ⊠ c)
  | 0, _, c => S.zero_mul c
  | n + 1, f, c => by
    simp only [finSum]
    rw [S.right_distrib, finSum_mul_right]

theorem finSum_comm : ∀ {m n : Nat} (f : Fin m → Fin n → R),
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j))
  | 0, n, _ => by
    simp only [finSum]
    exact finSum_zero.symm
  | m + 1, n, f => by
    simp only [finSum]
    rw [finSum_comm (m := m) (n := n)]
    rw [← finSum_add]

/-- Clip any scalar into `[0, 1]`: `min(1, max(0, x))`. -/
def clipUnit (x : R) : R :=
  S.min 𝟙 (S.max 𝟘 x)

/-- `clipUnit x` always lies in `[0, 1]`. -/
theorem clipUnit_mem_unit (x : R) : 𝟘 ≼ clipUnit x ∧ clipUnit x ≼ 𝟙 := by
  unfold clipUnit
  constructor
  · exact S.le_min S.zero_le_one (S.le_max_left 𝟘 x)
  · exact S.min_le_left 𝟙 (S.max 𝟘 x)

/-- Natural-number scalar multiple `n · x` via repeated addition. -/
def natScale : Nat → R → R
  | 0, _ => 𝟘
  | n + 1, x => natScale n x ⊞ x

theorem natScale_nonneg : ∀ (n : Nat) {x : R}, 𝟘 ≼ x → 𝟘 ≼ natScale n x
  | 0, _, _ => S.le_refl 𝟘
  | n + 1, _, hx => add_nonneg (natScale_nonneg n hx) hx

theorem natScale_le_natScale : ∀ (n : Nat) {a b : R}, a ≼ b → natScale n a ≼ natScale n b
  | 0, _, _, _ => S.le_refl 𝟘
  | n + 1, _, _, h => S.add_le_add (natScale_le_natScale n h) h

end Lemmas

end MGDAN
